package service

import (
	"strings"
	"testing"
)

// TestBuildOptionsTextLengthRunes 文本长度按字符（rune）计数，而不是字节数。
func TestBuildOptionsTextLengthRunes(t *testing.T) {
	// 1000 个中文字符：按 rune 应通过（字节数 3000 > 1000）
	req := &TtsRequest{Text: strings.Repeat("中", 1000), VoiceName: "speaker_a"}
	if _, err := buildOptions(req); err != nil {
		t.Errorf("1000 个中文字符应通过校验，got err: %v", err)
	}
	// 1001 个中文字符：应拒绝
	req.Text = strings.Repeat("中", 1001)
	if _, err := buildOptions(req); err == nil {
		t.Error("1001 个字符应被拒绝")
	}
	// 空文本：应拒绝
	req.Text = ""
	if _, err := buildOptions(req); err == nil {
		t.Error("空文本应被拒绝")
	}
}

// TestBuildOptionsDefaults 默认参数与 CLI 一致：temperature=0.7、max_new_tokens=1024。
func TestBuildOptionsDefaults(t *testing.T) {
	req := &TtsRequest{Text: "你好", VoiceName: "speaker_a"}
	opts, err := buildOptions(req)
	if err != nil {
		t.Fatalf("buildOptions 失败: %v", err)
	}
	if opts.Temperature != 0.7 {
		t.Errorf("默认 temperature = %v, want 0.7", opts.Temperature)
	}
	if opts.MaxNewTokens != 1024 {
		t.Errorf("默认 max_new_tokens = %d, want 1024", opts.MaxNewTokens)
	}
}
