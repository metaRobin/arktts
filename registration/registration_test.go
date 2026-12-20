package registration

import "testing"

// TestValidateReferenceText 参考文本校验：拒绝空值与上游文档占位符。
func TestValidateReferenceText(t *testing.T) {
	cases := []struct {
		name    string
		text    string
		wantErr bool
	}{
		{"empty", "", true},
		{"spaces", "   ", true},
		{"upstream_placeholder", "The exact transcript of the reference recording.", true},
		{"placeholder_trim", "  the exact transcript of the reference recording.  ", true},
		{"valid_chinese", "欢迎来到今天的深度解读", false},
		{"valid_english", "Hello, this is a reference recording.", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			err := ValidateReferenceText(c.text)
			if (err != nil) != c.wantErr {
				t.Errorf("ValidateReferenceText(%q) err = %v, wantErr %v", c.text, err, c.wantErr)
			}
		})
	}
}
