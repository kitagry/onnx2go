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
		{"require " + hf + " v0.4.58\nrequire " + text + " v0.38.0", hfArg},
		{"require " + hf + " v0.4.57\nreplace " + hf + " v0.4.57 => ./local\nrequire " + text + " v0.39.0", ""},
		{"require " + hf + " v0.4.59\nrequire " + text + " v0.37.0\nreplace " + text + " => ./local", ""},
	} {
		f, err := modfile.Parse("go.mod", []byte("module example.org/app\n\ngo 1.27.0\n"+tc.directives+"\n"), nil)
		if err != nil {
			t.Fatal(err)
		}
		hint := (modelRequirements{goMLX: true, directText: true}).hint(f)
		if tc.want == "" && hint != "" || tc.want != "" && !strings.HasSuffix(strings.TrimSpace(hint), "go get "+tc.want) {
			t.Errorf("%s: %q", tc.directives, hint)
		}
	}
}

func TestBGETransitiveReplacement(t *testing.T) {
	const old = "require golang.org/x/text v0.37.0\n"
	const pinned = "replace golang.org/x/text v0.37.0 => ./local\n"
	const next = "replace golang.org/x/text v0.38.0 => "
	const wildcard = "replace golang.org/x/text => ./local\n"
	for _, tc := range []struct {
		rules   string
		warning bool
	}{
		{pinned, true},
		{pinned + next + "./other", true},
		{pinned + next + "./local", false},
		{pinned + wildcard, false},
		{wildcard, false},
		{wildcard + next + "./other", true},
		{"replace golang.org/x/text v0.36.0 => ./unused", false},
	} {
		f, err := modfile.Parse("go.mod", []byte("module example.org/app\n\ngo 1.27.0\n"+old+tc.rules+"\n"), nil)
		if err != nil {
			t.Fatal(err)
		}
		hint := (modelRequirements{goMLX: true, directText: true}).hint(f)
		if tc.warning {
			if strings.Contains(hint, "go get") || !strings.Contains(hint, "replace") || !strings.Contains(hint, "golang.org/x/text v0.38.0") {
				t.Errorf("missing warning for %s: %q", tc.rules, hint)
			}
		} else if !strings.Contains(hint, "go get github.com/gomlx/go-huggingface/tokenizers/hftokenizer@v0.4.58") {
			t.Errorf("unexpected hint for %s: %q", tc.rules, hint)
		}
	}
}

func TestTokenizerRequirements(t *testing.T) {
	const base = `module example.org/app

go 1.27.0

require (
 github.com/gomlx/go-huggingface v0.4.58
 github.com/pkg/errors v0.9.1
 golang.org/x/text v0.38.0
)
`
	const rest = `require (
 github.com/gofrs/flock v0.13.0
 github.com/gomlx/compute v0.1.49
 github.com/google/uuid v1.6.0
 github.com/rivo/uniseg v0.4.7
 golang.org/x/sys v0.48.0
)
`
	withoutText := strings.Replace(base+rest, " golang.org/x/text v0.38.0", "", 1)
	f, err := modfile.Parse("go.mod", []byte(withoutText), nil)
	if err != nil {
		t.Fatal(err)
	}
	modern := (&Plan{Encoder: &Encoder{Modern: true}}).modelRequirements()
	if got := modern.hint(f); got != "In the output module, run:\n  GOWORK=off go get github.com/gomlx/go-huggingface/tokenizers/hftokenizer@v0.4.58" {
		t.Errorf("missing GoMLX package hint: %q", got)
	}
	if got := (modelRequirements{goMLX: true}).hint(f); got != "" {
		t.Errorf("unexpected hint: %q", got)
	}
	for _, tc := range []struct {
		mod     string
		missing bool
	}{
		{base, true},
		{base + rest, false},
		{base + strings.Replace(rest, " github.com/google/uuid v1.6.0", "", 1), true},
		{base + "replace github.com/gomlx/go-huggingface => ./local\n", false},
		{strings.Replace(base, "v0.4.58", "v0.4.59", 1), false},
	} {
		f, err := modfile.Parse("go.mod", []byte(tc.mod), nil)
		if err != nil {
			t.Fatal(err)
		}
		hint := (modelRequirements{goMLX: true, directText: true}).hint(f)
		if tc.missing {
			if !strings.HasSuffix(hint, "go get github.com/gomlx/go-huggingface/tokenizers/hftokenizer@v0.4.58") {
				t.Errorf("missing package hint: %q", hint)
			}
		} else if hint != "" {
			t.Errorf("unexpected hint: %q", hint)
		}
	}
}

func TestTokenizerHintWithoutDirectText(t *testing.T) {
	const hf = "github.com/gomlx/go-huggingface"
	const cmd = "In the output module, run:\n  GOWORK=off go get " + hf + "/tokenizers/hftokenizer@v0.4.58"
	const pinned = "require golang.org/x/text v0.37.0\nreplace golang.org/x/text v0.37.0 => ./local\n"
	for _, tc := range []struct{ mod, want string }{
		{"", cmd},
		{"require " + hf + " v0.4.58\nrequire golang.org/x/text v0.38.0", cmd},
		{"require " + hf + " v0.4.59", ""},
		{"require " + hf + " v0.4.58\nreplace " + hf + " v0.4.58 => ./local", ""},
		{pinned + "replace golang.org/x/text v0.38.0 => ./local", cmd},
		{pinned, "review"},
	} {
		f, err := modfile.Parse("go.mod", []byte("module example.org/app\n"+tc.mod+"\n"), nil)
		if err != nil {
			t.Fatal(err)
		}
		got := (modelRequirements{goMLX: true}).hint(f)
		if tc.want == "review" {
			if strings.Contains(got, "go get") || !strings.Contains(got, "Review the output module") {
				t.Error(got)
			}
		} else if got != tc.want {
			t.Errorf("%s: got %q", tc.mod, got)
		}
	}
}

func TestModernLocalTokenizerHint(t *testing.T) {
	const hf = "github.com/gomlx/go-huggingface"
	const local = "require " + hf + " v0.4.58\nreplace " + hf + " v0.4.58 => ./local\n"
	const text = "golang.org/x/text"
	const norm = "In the output module, run:\n  GOWORK=off go get " + text + "/unicode/norm@v0.38.0"
	modern := (&Plan{Encoder: &Encoder{Modern: true}}).modelRequirements()
	for _, tc := range []struct{ mod, want string }{
		{local, norm},
		{local + "require " + text + " v0.38.0", ""},
		{local + "require " + text + " v0.37.0\nreplace " + text + " v0.37.0 => ./text", ""},
		{strings.Replace(local, "./local", hf+" v0.4.59", 1), ""},
	} {
		f, err := modfile.Parse("go.mod", []byte("module example.org/app\n"+tc.mod+"\n"), nil)
		if err != nil {
			t.Fatal(err)
		}
		if got := modern.hint(f); got != tc.want {
			t.Errorf("%s: got %q", tc.mod, got)
		}
		if got := (modelRequirements{goMLX: true}).hint(f); got != "" {
			t.Errorf("unexpected hint: %s", got)
		}
	}
}

func TestModernPlannedReplacement(t *testing.T) {
	const hf = "github.com/gomlx/go-huggingface"
	const install = "In the output module, run:\n  GOWORK=off go get " + hf + "/tokenizers/hftokenizer@v0.4.58"
	const text = " golang.org/x/text/unicode/norm@v0.38.0"
	const replace = "replace " + hf + " v0.4.58 => ./local\n"
	modern := (&Plan{Encoder: &Encoder{Modern: true}}).modelRequirements()
	for _, tc := range []struct{ mod, want string }{
		{replace, install + text},
		{"replace " + hf + " => ./local", install + text},
		{"require " + hf + " v0.4.57\n" + replace, install + text},
		{replace + "require golang.org/x/text v0.38.0", install},
		{"replace " + hf + " v0.4.57 => ./local", install},
		{"", install},
	} {
		f, err := modfile.Parse("go.mod", []byte("module example.org/app\n"+tc.mod+"\n"), nil)
		if err != nil {
			t.Fatal(err)
		}
		if got := modern.hint(f); got != tc.want {
			t.Errorf("%s: got %q", tc.mod, got)
		}
		if got := (modelRequirements{goMLX: true}).hint(f); got != install {
			t.Errorf("unexpected hint: %q", got)
		}
	}
}
