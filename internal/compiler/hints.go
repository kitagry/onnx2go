package compiler

import (
	"strings"

	"golang.org/x/mod/modfile"
	"golang.org/x/mod/semver"
)

func bgeHint(f *modfile.File) string {
	var args []string
	for _, dep := range []struct{ path, pkg, version string }{
		{"github.com/gomlx/go-huggingface", "/tokenizers/hftokenizer", "v0.4.58"},
		{"golang.org/x/text", "/unicode/norm", "v0.38.0"},
	} {
		if needsRequirement(f, dep.path, dep.version) {
			args = append(args, dep.path+dep.pkg+"@"+dep.version)
		}
	}
	if len(args) == 0 {
		return ""
	}
	return "In the output module, run:\n  GOWORK=off go get " + strings.Join(args, " ")
}

func needsRequirement(f *modfile.File, path, version string) bool {
	for _, r := range f.Require {
		if r.Mod.Path != path {
			continue
		}
		for _, rep := range f.Replace {
			if rep.Old.Path == path && (rep.Old.Version == "" || rep.Old.Version == r.Mod.Version) {
				return false
			}
		}
		return semver.Compare(r.Mod.Version, version) < 0
	}
	return true
}
