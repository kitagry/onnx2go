package model

func axis(i int64, n int) int {
	if i < 0 {
		i += int64(n)
	}
	require(i >= 0 && i < int64(n), "axis out of range")
	return int(i)
}
