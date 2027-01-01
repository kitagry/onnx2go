package compiler

import (
	"strings"

	"golang.org/x/mod/modfile"
	"golang.org/x/mod/module"
	"golang.org/x/mod/semver"
)

func (r modelRequirements) hint(f *modfile.File) string {
	const hf = "github.com/gomlx/go-huggingface"
	const text = "golang.org/x/text"
	const textVersion = "v0.38.0"
	needsText := r.localText && requiredVersion(f, text) == ""
	directText := r.directText
	var args []string
	for _, dep := range []struct{ path, pkg, version string }{
		{hf, "/tokenizers/hftokenizer", "v0.4.58"},
		{text, "/unicode/norm", textVersion},
	} {
		current := requiredVersion(f, dep.path)
		target := replacementFor(f, dep.path, current)
		if dep.path == hf && needsText {
			effective := target
			if current == "" || target.Path == "" && semver.Compare(current, dep.version) < 0 {
				effective = replacementFor(f, hf, dep.version)
			}
			directText = effective.Path != "" && effective.Version == ""
		}
		if current != "" {
			if dep.path == hf && current == dep.version && target.Path == "" && (missingTokenizerImports(f) || needsText) {
				args = append(args, dep.path+dep.pkg+"@"+dep.version)
				continue
			}
			if semver.Compare(current, dep.version) >= 0 {
				continue
			}
			if target.Path != "" {
				if dep.path == text && len(args) != 0 && target != replacementFor(f, text, textVersion) {
					return "GoMLX v0.4.58 requires golang.org/x/text v0.38.0. Review the output module's replace directives and keep the same replacement for that version before installing GoMLX."
				}
				continue
			}
		}
		if dep.path == text && !directText {
			continue
		}
		args = append(args, dep.path+dep.pkg+"@"+dep.version)
	}
	if len(args) == 0 {
		return ""
	}
	return "In the output module, run:\n  GOWORK=off go get " + strings.Join(args, " ")
}

func missingTokenizerImports(f *modfile.File) bool {
	for _, path := range []string{
		"github.com/gofrs/flock", "github.com/gomlx/compute", "github.com/google/uuid",
		"github.com/pkg/errors", "github.com/rivo/uniseg", "golang.org/x/sys",
	} {
		if requiredVersion(f, path) == "" {
			return true
		}
	}
	return false
}

func requiredVersion(f *modfile.File, path string) string {
	for _, r := range f.Require {
		if r.Mod.Path == path {
			return r.Mod.Version
		}
	}
	return ""
}

func replacementFor(f *modfile.File, path, version string) module.Version {
	var general module.Version
	for _, rep := range f.Replace {
		if rep.Old.Path != path {
			continue
		}
		switch rep.Old.Version {
		case version:
			return rep.New
		case "":
			general = rep.New
		}
	}
	return general
}
