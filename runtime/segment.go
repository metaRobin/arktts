package runtime

import (
	"math"
	"strings"
)

// defaultMaxSegmentRunes 是分段合成时每段的最大字符数。
//
// 模型对长文本稳定性较差：输入过长时容易提前输出 EOS（截断）或进入局部重复。
// 按句切分并聚合到该长度内，可以让每段都落在模型的稳定区间。
const defaultMaxSegmentRunes = 80

// segmentGapSeconds 是分段拼接时插入的静音时长（秒）。
const segmentGapSeconds = 0.10

// segmentGapSamples 返回分段间静音样本数。
func segmentGapSamples(sampleRate int) int {
	if sampleRate <= 0 {
		return 0
	}
	return int(math.Round(segmentGapSeconds * float64(sampleRate)))
}

// SplitText 将待合成文本切分为分段合成的片段。
//
// 规则：
//  1. 先按 CleanText 规则归一化空白；
//  2. 长度不超过 maxRunes 时原样返回单片段；
//  3. 优先按句末标点（。！？；!?;）切句，并保留其后的闭合引号/括号；
//  4. 超长句再按次级标点（，,、：:）切分；仍超长时按字符数硬切，
//     并尽量避免切断连续的 ASCII 字母/数字（如 AH、GPT4）；
//  5. 将相邻小句贪心合并为不超过 maxRunes 的片段。
//
// 输入为空或仅含空白时返回 nil。
func SplitText(text string, maxRunes int) []string {
	if maxRunes <= 0 {
		maxRunes = defaultMaxSegmentRunes
	}
	clean := strings.Join(strings.Fields(text), " ")
	if clean == "" {
		return nil
	}
	if len([]rune(clean)) <= maxRunes {
		return []string{clean}
	}

	var segments []string
	var cur []rune
	flush := func() {
		if len(cur) == 0 {
			return
		}
		if s := strings.TrimSpace(string(cur)); s != "" {
			segments = append(segments, s)
		}
		cur = cur[:0]
	}
	appendPiece := func(piece []rune) {
		piece = trimRunesSpace(piece)
		if len(piece) == 0 {
			return
		}
		if len(cur) > 0 && len(cur)+len(piece) > maxRunes {
			flush()
		}
		if len(cur) > 0 && needSpace(cur[len(cur)-1], piece[0]) {
			cur = append(cur, ' ')
		}
		cur = append(cur, piece...)
	}

	for _, sent := range splitAfterRunes([]rune(clean), isSentenceEnd, isClosingRune) {
		for _, piece := range splitSentence(sent, maxRunes) {
			appendPiece(piece)
		}
	}
	flush()
	return segments
}

// splitSentence 将单个句子拆成不超过 maxRunes 的片段。
func splitSentence(sent []rune, maxRunes int) [][]rune {
	sent = trimRunesSpace(sent)
	if len(sent) <= maxRunes {
		return [][]rune{sent}
	}
	clauses := splitAfterRunes(sent, isClauseEnd, isClosingRune)
	var out [][]rune
	for _, c := range clauses {
		c = trimRunesSpace(c)
		if len(c) == 0 {
			continue
		}
		if len(c) <= maxRunes {
			out = append(out, c)
			continue
		}
		out = append(out, hardSplitRunes(c, maxRunes)...)
	}
	return out
}

// hardSplitRunes 按 maxRunes 硬切，并尽量避免切断连续 ASCII 字母/数字。
func hardSplitRunes(runes []rune, maxRunes int) [][]rune {
	var out [][]rune
	for len(runes) > 0 {
		runes = trimLeftSpaceRunes(runes)
		if len(runes) == 0 {
			break
		}
		if len(runes) <= maxRunes {
			if piece := trimRunesSpace(runes); len(piece) > 0 {
				out = append(out, piece)
			}
			break
		}
		cut := maxRunes
		for cut > 0 && isASCIIAlnum(runes[cut-1]) && isASCIIAlnum(runes[cut]) {
			cut--
		}
		if cut == 0 {
			cut = maxRunes
		}
		if piece := trimRunesSpace(runes[:cut]); len(piece) > 0 {
			out = append(out, piece)
		}
		runes = runes[cut:]
	}
	return out
}

// splitAfterRunes 在满足 isEnd 的字符（及其后的 isEnd/isClosing 连续字符）之后切分。
func splitAfterRunes(runes []rune, isEnd, isClosing func(rune) bool) [][]rune {
	var out [][]rune
	start := 0
	for i := 0; i < len(runes); i++ {
		if !isEnd(runes[i]) {
			continue
		}
		j := i + 1
		for j < len(runes) && (isEnd(runes[j]) || isClosing(runes[j])) {
			j++
		}
		out = append(out, runes[start:j])
		start = j
		i = j - 1
	}
	if start < len(runes) {
		out = append(out, runes[start:])
	}
	return out
}

func isSentenceEnd(r rune) bool {
	switch r {
	case '。', '！', '？', '；', '!', '?', ';':
		return true
	}
	return false
}

func isClauseEnd(r rune) bool {
	switch r {
	case '，', ',', '、', '：', ':':
		return true
	}
	return false
}

func isClosingRune(r rune) bool {
	switch r {
	case '”', '’', '」', '』', '）', '】', '》', '〉', '"', '\'', ')', ']', '}':
		return true
	}
	return false
}

func isASCIIAlnum(r rune) bool {
	return (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')
}

// needSpace 判断拼接两个片段时是否需要补一个空格（主要用于英文句子边界）。
func needSpace(prev, next rune) bool {
	if isASCIIAlnum(prev) && isASCIIAlnum(next) {
		return true
	}
	switch prev {
	case '.', '!', '?', ',', ':', ';':
		return isASCIIAlnum(next)
	}
	return false
}

func trimLeftSpaceRunes(runes []rune) []rune {
	for len(runes) > 0 && runes[0] == ' ' {
		runes = runes[1:]
	}
	return runes
}

func trimRunesSpace(runes []rune) []rune {
	for len(runes) > 0 && (runes[0] == ' ' || runes[len(runes)-1] == ' ') {
		if runes[0] == ' ' {
			runes = runes[1:]
		} else {
			runes = runes[:len(runes)-1]
		}
	}
	return runes
}
