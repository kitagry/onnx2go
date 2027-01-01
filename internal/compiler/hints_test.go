package compiler

import (
	"strings"
	"testing"

	"golang.org/x/mod/modfile"
)

func TestBGEHint(t *testing.T) {
	const hf = "github.com/gomlx/go-huggingface"
	const text = "golang.org/x/text"
	const hfArg = hf + "/tokenizers/hftokenizer@v0.4.58"
	const textArg = text + "/unicode/norm@v0.38.0"
	for _, tc := range []struct{ directives, want string }{
		{"", hfArg + " " + textArg},
		{"require " + hf + " v0.4.59", textArg},
		{"require " + text + " v0.39.0", hfArg},
		{"require " + hf + " v0.4.57\nrequire " + text + " v0.38.0", hfArg},
		{"require " + hf + " v0.4.58\nrequire " + text + " v0.38.0", ""},
		{"require " + hf + " v0.4.57\nreplace " + hf + " v0.4.57 => ./local\nrequire " + text + " v0.39.0", ""},
		{"require " + hf + " v0.4.59\nrequire " + text + " v0.37.0\nreplace " + text + " => ./local", ""},
	} {
		f, err := modfile.Parse("go.mod", []byte("module example.org/app\n\ngo 1.27.0\n"+tc.directives+"\n"), nil)
		if err != nil {
			t.Fatal(err)
		}
		hint := bgeHint(f)
		if tc.want == "" && hint != "" || tc.want != "" && !strings.HasSuffix(strings.TrimSpace(hint), "go get "+tc.want) {
			t.Errorf("%s: %q", tc.directives, hint)
		}
	}
}
