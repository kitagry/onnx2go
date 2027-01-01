package compiler

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func fixedModel(t *testing.T, env string) []byte {
	t.Helper()
	path := os.Getenv(env)
	if path == "" {
		t.Skip("set " + env)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestBGEIdentity(t *testing.T) {
	raw := fixedModel(t, "BGE_MODEL")
	m, err := Decode(raw)
	if err != nil {
		t.Fatal(err)
	}
	p, err := Analyze(m)
	if err != nil {
		t.Fatal(err)
	}
	if p.Encoder.BGE {
		t.Fatal("selected BGE without checking the model checksum")
	}
	weights := p.Constants[p.Encoder.Fields[0]].Raw
	i := bytes.Index(raw, weights)
	if len(weights) == 0 || i < 0 {
		t.Fatal("missing embedding weights")
	}
	raw[i] ^= 1
	if err := Generate(raw, filepath.Join(t.TempDir(), "model")); err == nil || !strings.Contains(err.Error(), "checksum") {
		t.Fatalf("modified model: %v", err)
	}
}

func TestBGEModule(t *testing.T) {
	raw := fixedModel(t, "BGE_MODEL")
	t.Chdir(t.TempDir())
	if err := Generate(raw, "standalone"); err == nil || !strings.Contains(err.Error(), "go mod init") {
		t.Fatal(err)
	}
	for _, name := range []string{"standalone", "go.mod", "go.sum"} {
		if _, err := os.Stat(name); !os.IsNotExist(err) {
			t.Fatal("unexpected file", name, err)
		}
	}
	const mod = "module example.org/app\n\ngo 1.27.0\n"
	for path, data := range map[string]string{"go.mod": mod, "go.sum": "existing"} {
		if err := os.WriteFile(path, []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	t.Setenv("PATH", "")
	if err := Generate(raw, "model"); err != nil {
		t.Fatal(err)
	}
	if err := Generate(raw, "model"); !errors.Is(err, os.ErrExist) {
		t.Fatal(err)
	}
	if err := Generate(raw, "nested/other"); err != nil {
		t.Fatal(err)
	}
	for path, want := range map[string]string{"go.mod": mod, "go.sum": "existing"} {
		if got, err := os.ReadFile(path); err != nil || string(got) != want {
			t.Fatal("modified", path, err)
		}
	}
}

func TestBGEVendor(t *testing.T)    { testVendor(t, fixedModel(t, "BGE_MODEL")) }
func TestModernVendor(t *testing.T) { testVendor(t, fixedModel(t, "MODERNBERT_ONNX")) }

func testVendor(t *testing.T, raw []byte) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "vendor"), 0700); err != nil {
		t.Fatal(err)
	}
	original := map[string]string{
		"go.mod":             "module example.org/app\n\ngo 1.27.0\n",
		"go.sum":             "",
		"vendor/modules.txt": "# example.org/other v1.0.0\n",
		"vendor/other":       "existing",
	}
	if err := os.WriteFile(filepath.Join(root, "go.mod"), []byte(original["go.mod"]), 0600); err != nil {
		t.Fatal(err)
	}
	if err := Generate(raw, filepath.Join(root, "empty")); err == nil || !strings.Contains(err.Error(), "go mod vendor") {
		t.Fatalf("empty vendor: %v", err)
	}
	for name, data := range original {
		if err := os.WriteFile(filepath.Join(root, name), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	output := filepath.Join(root, "model")
	if err := Generate(raw, output); err == nil || !strings.Contains(err.Error(), "go mod vendor") {
		t.Fatalf("vendor: %v", err)
	}
	if _, err := os.Stat(output); !os.IsNotExist(err) {
		t.Fatal("created output")
	}
	for name, want := range original {
		data, err := os.ReadFile(filepath.Join(root, name))
		if err != nil || string(data) != want {
			t.Fatal(name, err)
		}
	}
}

func TestBGEVendorDestination(t *testing.T) {
	root := t.TempDir()
	original := []byte("module example.org/app\n\ngo 1.27.0\n")
	path := filepath.Join(root, "go.mod")
	if err := os.WriteFile(path, original, 0600); err != nil {
		t.Fatal(err)
	}
	if err := Generate(fixedModel(t, "BGE_MODEL"), filepath.Join(root, "vendor")); err == nil || !strings.Contains(err.Error(), "vendor") {
		t.Fatal("vendor output", err)
	}
	if got, err := os.ReadFile(path); err != nil || !bytes.Equal(got, original) {
		t.Fatal("modified module", err)
	}
	for _, name := range []string{"vendor", "go.sum"} {
		if _, err := os.Stat(filepath.Join(root, name)); !os.IsNotExist(err) {
			t.Fatal("created", name, err)
		}
	}
}
