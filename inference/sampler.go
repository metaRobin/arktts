package inference

import (
	"math"
	"slices"
	"sync"
)

// sampleBuffers 是 Sample 复用的三块临时缓冲区。
// 每次调用都会完整覆盖其内容（order 全量初始化，work1/work2 全量赋值），
// 因此跨调用复用不存在残留数据影响结果的风险。
type sampleBuffers struct {
	order []int
	work1 []float64
	work2 []float64
}

// maxPooledSampleLen 限制池中缓冲区的容量上限（元素数），
// 避免超大 vocab 的缓冲区长期滞留池中占用内存。
const maxPooledSampleLen = 8192

// sampleBufferPool 复用采样临时缓冲区，降低高频采样（单请求约 2000 次调用）的 GC 压力。
var sampleBufferPool = sync.Pool{
	New: func() any { return &sampleBuffers{} },
}

// resize 将三块缓冲区调整为长度 n（容量不足时重新分配）。
func (b *sampleBuffers) resize(n int) {
	if cap(b.order) < n {
		b.order = make([]int, n)
	} else {
		b.order = b.order[:n]
	}
	if cap(b.work1) < n {
		b.work1 = make([]float64, n)
	} else {
		b.work1 = b.work1[:n]
	}
	if cap(b.work2) < n {
		b.work2 = make([]float64, n)
	} else {
		b.work2 = b.work2[:n]
	}
}

// Sample 执行 top-p/top-k 采样，精确复刻 Python 端 _sample 函数的逻辑。
//
// 步骤：
//  1. 按 logits 值降序排序索引（平局时高索引优先，匹配 np.argsort[::-1]）
//  2. 对排序后的值计算 softmax
//  3. 计算累积概率
//  4. 标记移除：累积概率 > topP 或排名 >= topK（但始终保留 top-1）
//  5. 将被移除 token 的 logit 设为 -Inf
//  6. 按 temperature 缩放（带 max(temperature, 1e-5) 保护）
//  7. 对缩放后的 logits 计算 softmax
//  8. 使用 Gumbel-max 技巧采样：argmax(probs / (-log(clip(uniform, 1e-12, 1.0))))
//
// 返回采样的 token 索引。
//
// 缓冲区复用优化：原始 8 个 make（order/sortedValues/base/cumulative/removed/masked/scaled/probs）
// 合并为 3 个：order（排序索引）、work1（base→cumulative）、work2（masked→scaled→probs）。
// sortedValues 省略（直接用 logits[order[i]]），removed 省略（直接在构造 masked 时判断）。
// 三块缓冲区经 sampleBufferPool 跨调用复用，排序用 slices.SortFunc 避免反射分配。
func Sample(logits []float32, temperature, topP float64, topK int, rng *PCG64) int {
	n := len(logits)
	if n == 0 {
		return 0
	}

	buf := sampleBufferPool.Get().(*sampleBuffers)
	defer func() {
		// 超大缓冲区不归还，避免池被长期占用
		if cap(buf.order) > maxPooledSampleLen {
			buf.order = nil
		}
		if cap(buf.work1) > maxPooledSampleLen {
			buf.work1 = nil
		}
		if cap(buf.work2) > maxPooledSampleLen {
			buf.work2 = nil
		}
		sampleBufferPool.Put(buf)
	}()
	buf.resize(n)

	order := buf.order
	work1 := buf.work1
	work2 := buf.work2

	// 步骤 1：按 logit 值降序排序索引
	// 平局时高索引优先，精确匹配 Python np.argsort(values)[::-1] 的行为。
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		la, lb := logits[a], logits[b]
		if la != lb {
			if la > lb {
				return -1 // a 排在前（降序）
			}
			return 1
		}
		// 值相等：高索引优先
		if a > b {
			return -1
		}
		if a < b {
			return 1
		}
		return 0
	})

	// 步骤 2：base = softmax(sortedValues)
	// 省略 sortedValues 切片，直接通过 order[i] 索引 logits
	maxVal := float64(logits[order[0]]) // order[0] 是最大值（降序排序）
	var sum float64
	for i, idx := range order {
		work1[i] = math.Exp(float64(logits[idx]) - maxVal)
		sum += work1[i]
	}
	for i := range work1 {
		work1[i] /= sum
	}

	// 步骤 3：cumulative（原地覆盖 base，base 之后不再需要）
	for i := 1; i < n; i++ {
		work1[i] += work1[i-1]
	}

	// 步骤 4+5：masked = values.copy()，被移除的设为 -Inf
	// 省略 removed []bool，直接在构造 masked 时用 cumulative 判断
	for i := 0; i < n; i++ {
		work2[i] = float64(logits[i])
	}
	for i := 1; i < n; i++ { // i=0 始终不移除
		if work1[i] > topP || i >= topK {
			work2[order[i]] = math.Inf(-1)
		}
	}

	// 步骤 6：scaled = masked / temp（原地覆盖 masked）
	temp := math.Max(temperature, 1e-5)
	for i := range work2 {
		work2[i] /= temp
	}

	// 步骤 7：probs = softmax(scaled)（原地覆盖 scaled）
	maxScaled := math.Inf(-1)
	for _, v := range work2 {
		if v > maxScaled {
			maxScaled = v
		}
	}
	var probSum float64
	for i := range work2 {
		work2[i] = math.Exp(work2[i] - maxScaled)
		probSum += work2[i]
	}
	for i := range work2 {
		work2[i] /= probSum
	}

	// 步骤 8：Gumbel-max 采样
	// noise = -log(clip(rng.random(), 1e-12, 1.0))
	// result = argmax(probs / noise)
	// 注意：被移除 token 的 probs 为 0，score = 0/noise = 0，不会被选中
	bestIdx := 0
	bestScore := math.Inf(-1)
	for i := 0; i < n; i++ {
		u := rng.Float64()
		if u < 1e-12 {
			u = 1e-12
		}
		// rng.Float64() 返回 [0, 1)，不会超过 1.0，无需上裁剪
		noise := -math.Log(u)
		score := work2[i] / noise
		if score > bestScore {
			bestScore = score
			bestIdx = i
		}
	}

	return bestIdx
}
