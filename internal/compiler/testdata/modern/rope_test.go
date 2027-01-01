package model

import "testing"

func TestRotaryRounding(t *testing.T) {
	for _, tc := range []struct{ theta, sin, cos float32 }{
		{0, 0, 1}, {1, .84147096, .5403023}, {33, .99991184, -.0132767465}, {46, .90178835, -.43217793}, {66, -.026551154, -.99964744}, {8191, -.7630068, -.64639044}, {.08538985, .08528612, .9963565},
	} {
		s, c := rotaryAngles(tc.theta)
		if s != tc.sin || c != tc.cos {
			t.Errorf("%g got %g, %g", tc.theta, s, c)
		}
	}
}
