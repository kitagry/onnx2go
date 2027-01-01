package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestBGEHints(t *testing.T) {
	testHints(t, "BGE_MODEL", " golang.org/x/text/unicode/norm@v0.38.0")
}

func TestModernHints(t *testing.T) { testHints(t, "MODERNBERT_ONNX", "") }

func testHints(t *testing.T, env, extra string) {
	model := os.Getenv(env)
	if model == "" {
		t.Skip("set " + env)
	}
	model, err := filepath.Abs(model)
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	cli := filepath.Join(root, "onnx2go")
	cmd := exec.Command("go", "build", "-buildvcs=false", "-o", cli, ".")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("%v: %s", err, out)
	}
	t.Chdir(root)
	if err := os.Mkdir("app", 0700); err != nil {
		t.Fatal(err)
	}
	const mod = "module example.org/app\n\ngo 1.27.0\n"
	files := map[string]string{"go.mod": "module example.org/caller\n\ngo 1.27.0\n", "go.work": "go 1.27.0\n\nuse .\n", "app/go.mod": mod}
	for path, data := range files {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	generate := func(path string, fail bool) string {
		t.Helper()
		cmd := exec.Command(cli, "generate", model, "--output", path)
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr
		cmd.Env = append(os.Environ(), "GOWORK="+filepath.Join(root, "go.work"), "GOPROXY=off")
		err := cmd.Run()
		if (err != nil) != fail || stdout.Len() != 0 {
			t.Fatalf("generate: %v %s", err, stderr.String())
		}
		for path, want := range files {
			if data, err := os.ReadFile(path); err != nil || string(data) != want {
				t.Errorf("changed %s", path)
			}
		}
		for _, file := range []string{"go.sum", "go.work.sum", "app/go.sum"} {
			if _, err := os.Stat(file); !os.IsNotExist(err) {
				t.Errorf("created %s", file)
			}
		}
		return stderr.String()
	}
	install := "In the output module, run:\n  GOWORK=off go get github.com/gomlx/go-huggingface/tokenizers/hftokenizer@v0.4.58" + extra + "\n"
	if hint := generate("app/model", false); hint != install {
		t.Errorf("missing install hint: %q", hint)
	}
	if hint := generate("app/model", true); strings.Contains(hint, "go get") {
		t.Fatal("hint on failure")
	}
	files["app/go.mod"] = mod + "\nrequire github.com/gomlx/go-huggingface v0.4.59\nrequire golang.org/x/text v0.39.0\n"
	if err := os.WriteFile("app/go.mod", []byte(files["app/go.mod"]), 0600); err != nil {
		t.Fatal(err)
	}
	if hint := generate("app/second", false); hint != "" {
		t.Errorf("unexpected hint: %q", hint)
	}
}
