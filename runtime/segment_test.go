package runtime

import (
	"strings"
	"testing"
)

// TestSplitTextShortUnchanged 短文本不切分，原样返回。
func TestSplitTextShortUnchanged(t *testing.T) {
	text := "你好，这是 ArkTTS 的语音合成测试。"
	segs := SplitText(text, 80)
	if len(segs) != 1 || segs[0] != text {
		t.Fatalf("短文本应返回单片段原文本，got %q", segs)
	}
}

// TestSplitTextEmpty 空白文本返回 nil。
func TestSplitTextEmpty(t *testing.T) {
	if segs := SplitText("  \n\t ", 80); segs != nil {
		t.Fatalf("空白文本应返回 nil，got %q", segs)
	}
}

// TestSplitTextChineseWithinLimit 长中文段落按句切分，每段不超过上限且不丢内容。
func TestSplitTextChineseWithinLimit(t *testing.T) {
	clean := "近年来，随着资本市场互联互通机制不断深化，A股与H股之间的联动日益紧密。AH股溢价指数作为衡量两地上市企业股价差异的重要指标，受到机构投资者的广泛关注。分析人士指出，在人民币汇率保持基本稳定、南向资金持续流入的背景下，AH股估值差异有望逐步收敛，相关配置机会值得重点跟踪。展望未来，随着AH股两地上市的优质企业不断增加，跨境资金流动更加便利，投资者对AH股的研究需求也在持续提升。机构建议，应结合基本面、估值水平和汇率变动等多重因素，审慎评估AH股的投资价值，把握市场结构性机会。"
	segs := SplitText(clean, 80)
	if len(segs) < 2 {
		t.Fatalf("长文本应切分为多段，got %d 段", len(segs))
	}
	for i, seg := range segs {
		if n := len([]rune(seg)); n > 80 {
			t.Errorf("第 %d 段长度 %d 超过上限 80: %q", i, n, seg)
		}
		if strings.TrimSpace(seg) == "" {
			t.Errorf("第 %d 段为空", i)
		}
	}
	// 中文无空格，拼接后应与原文完全一致
	if joined := strings.Join(segs, ""); joined != clean {
		t.Errorf("切分后内容不一致:\n got: %s\nwant: %s", joined, clean)
	}
	// AH股 不应被切段拆开
	for i, seg := range segs {
		if strings.HasSuffix(seg, "A") || strings.HasSuffix(seg, "H") || strings.HasPrefix(seg, "股") {
			t.Errorf("第 %d 段在 AH股 中间被切断: %q", i, seg)
		}
	}
}

// TestSplitTextEnglishWordsIntact 无标点的长英文按上限硬切，不切断单词。
func TestSplitTextEnglishWordsIntact(t *testing.T) {
	text := strings.Repeat("hello world ", 30)
	segs := SplitText(text, 80)
	if len(segs) < 2 {
		t.Fatalf("长英文应切分为多段，got %d 段", len(segs))
	}
	for i, seg := range segs {
		if n := len([]rune(seg)); n > 80 {
			t.Errorf("第 %d 段长度 %d 超过上限 80", i, n)
		}
		for _, w := range strings.Fields(seg) {
			if w != "hello" && w != "world" {
				t.Errorf("第 %d 段出现被切断的单词 %q: %q", i, w, seg)
			}
		}
	}
}

// TestSplitTextNoPunctuation 无标点长中文按长度硬切，仍满足上限并保留全部内容。
func TestSplitTextNoPunctuation(t *testing.T) {
	text := strings.Repeat("字母混读场景测试", 25)
	segs := SplitText(text, 80)
	if len(segs) < 2 {
		t.Fatalf("长文本应被切分，got %d 段", len(segs))
	}
	for i, seg := range segs {
		if n := len([]rune(seg)); n == 0 || n > 80 {
			t.Errorf("第 %d 段长度 %d 非法: %q", i, n, seg)
		}
	}
	if joined := strings.Join(segs, ""); joined != text {
		t.Errorf("硬切后内容丢失: got len=%d want len=%d", len([]rune(joined)), len([]rune(text)))
	}
}

// TestSplitTextPreservesClosingQuotes 句末标点后的闭合引号跟随前句，不会单独成段。
func TestSplitTextPreservesClosingQuotes(t *testing.T) {
	text := strings.Repeat("他说：“今天的市场表现非常强劲。”随后大家继续讨论下一个话题。", 4)
	segs := SplitText(text, 80)
	for i, seg := range segs {
		if strings.HasPrefix(seg, "”") || strings.HasPrefix(seg, "）") {
			t.Errorf("第 %d 段不应以闭合符号开头: %q", i, seg)
		}
	}
	if joined := strings.Join(segs, ""); joined != text {
		t.Errorf("切分后内容不一致")
	}
}

// TestSegmentGapSamples 分段静音样本数计算。
func TestSegmentGapSamples(t *testing.T) {
	if got := segmentGapSamples(44100); got != 4410 {
		t.Fatalf("segmentGapSamples(44100) = %d, want 4410", got)
	}
	if got := segmentGapSamples(0); got != 0 {
		t.Fatalf("segmentGapSamples(0) = %d, want 0", got)
	}
}
