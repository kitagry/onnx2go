package model

import "math"

// Eigen 5.0.1 selects these constants and fused operations on CPUs with FMA.
func angles(theta float32) (float32, float32) {
	x := float32(math.Abs(float64(theta)))
	quadrant := float32(math.RoundToEven(float64(float32(x * 0.636619746685028076171875))))
	x = fused(quadrant, -1.57079601287841796875, x)
	x = fused(quadrant, -3.1391647326017846353352069854736328125e-07, x)
	x = fused(quadrant, -5.390302529957764765544681040410068817436695098876953125e-15, x)
	square := float32(x * x)
	cosine := fused(2.4372266125283204019069671630859375e-05, square, -.00138865201734006404876708984375)
	cosine = fused(cosine, square, .041666619479656219482421875)
	cosine = fused(cosine, square, -.5)
	cosine = fused(cosine, square, 1)
	sine := fused(-.0001959234114083702898469196984621021329076029360294342041015625, square, .00833268736556168516937947998712843400426208972930908203125)
	sine = fused(sine, square, -.16666662039822982555037356178218033164739608764648437500)
	sine = fused(float32(sine*square), x, x)
	n := int(quadrant)
	if n&1 != 0 {
		sine, cosine = cosine, sine
	}
	if (n&2 != 0) != math.Signbit(float64(theta)) {
		sine = -sine
	}
	if (n+1)&2 != 0 {
		cosine = -cosine
	}
	return sine, cosine
}
