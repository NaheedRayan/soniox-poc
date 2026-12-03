package main

import "fmt"

type Tick struct {
	Left  float64
	Label string
}

func init() {
	funcs["ticks"] = func(dur float64) []Tick {
		step := 60.0
		switch {
		case dur > 3600:
			step = 600
		case dur > 1500:
			step = 300
		case dur > 400:
			step = 120
		}
		var out []Tick
		for t := 0.0; t <= dur; t += step {
			out = append(out, Tick{Left: pct(t, dur), Label: clockStr(t)})
		}
		return out
	}
	funcs["pct"] = func(f float64) string { return fmt.Sprintf("%.2f", f) }
}

func init() {
	funcs["mulPct"] = func(a, b float64) float64 {
		if b == 0 {
			return 0
		}
		return a / b * 100
	}
}
