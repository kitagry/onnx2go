//go:build !arm64

package model

func angles(theta float32) (float32, float32) { return rotaryAngles(theta) }
