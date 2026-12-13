package main

import (
	"fmt"
	"html/template"
	"math"
	"strings"
)

var funcs = template.FuncMap{
	"clock": func(s float64) string {
		t := int(s + 0.5)
		if t >= 3600 {
			return fmt.Sprintf("%d:%02d:%02d", t/3600, t/60%60, t%60)
		}
		return fmt.Sprintf("%02d:%02d", t/60, t%60)
	},
	"usd": func(f float64) string {
		if f == 0 {
			return "$0"
		}
		if f < 0.01 {
			return fmt.Sprintf("$%.4f", f)
		}
		return fmt.Sprintf("$%.3f", f)
	},
	"secs":  func(ms int64) string { return fmt.Sprintf("%.1fs", float64(ms)/1000) },
	"f1":    func(f float64) string { return fmt.Sprintf("%.1f", f) },
	"f0":    func(f float64) string { return fmt.Sprintf("%.0f", f) },
	"color": func(i int) string { return palette[i%len(palette)] },
	"add1":  func(i int) int { return i + 1 },
}

// Hues chosen to stay distinguishable on the dark surface and for the
// common colour-vision deficiencies; topics keep one colour in every lane.
var palette = []string{"#7aa2ff", "#f2a65a", "#5ed3a3", "#e06c9f", "#b79cff", "#e7d36a", "#4fc3d9", "#ff8a6b"}

type Block struct {
	Left, Width float64
	Label, Tip  string
	Color       int
	Start       float64
}

type Lane struct {
	Engine, Title string
	Blocks        []Block
}

type Bar struct{ Left, Width, H float64 }

type DensityLane struct {
	Engine, Title string
	Bars          []Bar
}

type EngineView struct {
	*Engine
	Total, PerHour, Speed float64
	Words                 int
	CostPct               float64
	ErrCalls, OkCalls     int
	Waste                 float64
}

type TopicKey struct {
	Name  string
	Color int
}

type View struct {
	Run        *Run
	Dur        float64
	Engines    []*EngineView
	Lanes      []Lane
	Density    []DensityLane
	Topics     []TopicKey
	Drift      string
	DriftN     int
	Saving     string
	SavingNote string
	Running    bool
	AnyCost    bool

	// OpenCode LLM comparison
	HasOpenCode  bool
	Models       []ocModel
	Defaults     map[string]bool
	Sources      []*Engine // engines with a transcript to feed the models
	LLMRows      []LLMRow
	LLMRunning   bool
	Judges       []*JudgeRun
	Plan         string
	GoUsage      *GoUsage
	JudgeDefault string
	HasOC        bool // an OpenCode key is set
	HasGoogle    bool // Gemini-direct models are offered
	JudgeOK      bool // at least one finished output to grade
}

// LLMRow is one priced segmentation call; Baseline marks the Gemini-direct
// call the run already made, so every OpenCode model is read against it.
type LLMRow struct {
	*LLMResult
	Baseline bool
	Note     string
	Prompt   int
	PerHour  float64
	CostPct  float64
	VsBase   string
	Topics   int
	Q        Quality
	Idx      int
}

func pct(v, dur float64) float64 {
	if dur <= 0 {
		return 0
	}
	return math.Max(0, math.Min(100, v/dur*100))
}

func buildView(r *Run) *View {
	v := &View{Run: r, Dur: r.Dur, Running: !r.Done}
	order := []string{"soniox", "gemini"}

	topicIdx := map[string]int{}
	for i, t := range r.Meta.Topics {
		topicIdx[strings.TrimSpace(t)] = i
		v.Topics = append(v.Topics, TopicKey{strings.TrimSpace(t), i})
	}
	colorOf := func(topic string) int {
		topic = strings.TrimSpace(topic)
		if i, ok := topicIdx[topic]; ok {
			return i
		}
		topicIdx[topic] = len(topicIdx)
		v.Topics = append(v.Topics, TopicKey{topic, topicIdx[topic]})
		return topicIdx[topic]
	}

	var maxTotal, maxBin float64
	bins := map[string][]float64{}
	binSize := math.Max(5, math.Round(r.Dur/150))
	for _, k := range order {
		e := r.Engines[k]
		if e == nil || !e.Enabled {
			continue
		}
		ev := &EngineView{Engine: e, Total: e.TranscribeUSD + e.SegmentUSD, Words: words(e.Entries)}
		if r.Dur > 0 {
			ev.PerHour = ev.Total / (r.Dur / 3600)
		}
		if e.TranscribeMs > 0 {
			ev.Speed = r.Dur / (float64(e.TranscribeMs) / 1000)
		}
		for _, c := range e.Calls {
			if c.Status == "ok" {
				ev.OkCalls++
			} else {
				ev.ErrCalls++
				ev.Waste += c.USD
			}
		}
		maxTotal = math.Max(maxTotal, ev.Total)
		if ev.Total > 0 {
			v.AnyCost = true
		}
		v.Engines = append(v.Engines, ev)

		if len(e.Segments) > 0 {
			l := Lane{Engine: k, Title: e.Label}
			for _, s := range e.Segments {
				l.Blocks = append(l.Blocks, Block{
					Left: pct(s.Start, r.Dur), Width: math.Max(0.4, pct(s.End-s.Start, r.Dur)),
					Label: s.Topic, Color: colorOf(s.Topic), Start: s.Start,
					Tip: fmt.Sprintf("%s · %s – %s", s.Topic, clockStr(s.Start), clockStr(s.End)),
				})
			}
			v.Lanes = append(v.Lanes, l)
		}
		if len(e.Entries) > 0 && r.Dur > 0 {
			n := int(math.Ceil(r.Dur / binSize))
			b := make([]float64, n)
			for _, en := range e.Entries {
				w := float64(len(strings.Fields(en.Text)))
				span := math.Max(en.End-en.Start, 0.5)
				for t := en.Start; t < en.End || t == en.Start; t += binSize / 4 {
					i := int(t / binSize)
					if i >= 0 && i < n {
						b[i] += w / (span / (binSize / 4))
					}
					if en.End <= en.Start {
						break
					}
				}
			}
			for _, x := range b {
				maxBin = math.Max(maxBin, x)
			}
			bins[k] = b
		}
	}
	for _, k := range order {
		b, ok := bins[k]
		if !ok || maxBin == 0 {
			continue
		}
		dl := DensityLane{Engine: k, Title: r.Engines[k].Label}
		for i, x := range b {
			dl.Bars = append(dl.Bars, Bar{Left: pct(float64(i)*binSize, r.Dur), Width: pct(binSize, r.Dur), H: x / maxBin * 100})
		}
		v.Density = append(v.Density, dl)
	}
	for _, ev := range v.Engines {
		if maxTotal > 0 {
			ev.CostPct = ev.Total / maxTotal * 100
		}
	}

	// Boundary drift: for topics both engines found, how far apart did they
	// start each one? Small drift = the engines agree on the lesson's shape.
	s, g := r.Engines["soniox"], r.Engines["gemini"]
	if s != nil && g != nil && len(s.Segments) > 0 && len(g.Segments) > 0 {
		first := func(segs []Segment) map[string]float64 {
			m := map[string]float64{}
			for _, x := range segs {
				t := strings.TrimSpace(x.Topic)
				if _, ok := m[t]; !ok {
					m[t] = x.Start
				}
			}
			return m
		}
		a, b := first(s.Segments), first(g.Segments)
		var sum float64
		for t, sa := range a {
			if sb, ok := b[t]; ok {
				sum += math.Abs(sa - sb)
				v.DriftN++
			}
		}
		if v.DriftN > 0 {
			v.Drift = fmt.Sprintf("%.0f", sum/float64(v.DriftN))
		}
	}

	if len(v.Engines) == 2 && v.Engines[0].Total > 0 && v.Engines[1].Total > 0 {
		sx, gm := r.Engines["soniox"], r.Engines["gemini"]
		if sx != nil && gm != nil && sx.Status == "done" && gm.Status == "done" {
			sT, gT := sx.TranscribeUSD, gm.TranscribeUSD
			if gT > 0 {
				v.Saving = fmt.Sprintf("%.0f%%", (1-sT/gT)*100)
				v.SavingNote = "cheaper on transcription alone (segmentation is the same Gemini call in both)"
			}
		}
	}
	v.Models, v.Defaults = ocModels, ocDefault
	// The model comparison always runs on the Soniox transcript.
	if e := r.Engines[llmSource]; e != nil && len(e.Entries) > 0 {
		v.Sources = append(v.Sources, e)
	}
	buildLLM(v, r, colorOf)
	return v
}

func buildLLM(v *View, r *Run, colorOf func(string) int) {
	base := map[string]float64{} // source engine -> Gemini-direct segmentation cost
	add := func(row LLMRow) {
		row.Prompt = row.Fresh + row.CacheRead + row.CacheWrite
		if r.Dur > 0 {
			row.PerHour = row.USD / (r.Dur / 3600)
		}
		seen := map[string]bool{}
		for _, s := range row.Segments {
			seen[strings.TrimSpace(s.Topic)] = true
		}
		row.Topics = len(seen)
		if e := r.Engines[row.Source]; e != nil && row.Status == "done" {
			row.Q = measure(row.Segments, row.Summary, e.Entries, r.Meta.Topics, r.Dur, e.Segments)
			if row.Baseline {
				row.Q.HasDrift = false // it is the reference
			}
			v.JudgeOK = v.JudgeOK || len(row.Segments) > 0
		}
		row.Idx = len(v.LLMRows)
		v.LLMRows = append(v.LLMRows, row)
	}
	for _, k := range []string{llmSource} {
		e := r.Engines[k]
		if e == nil {
			continue
		}
		for _, c := range e.Calls {
			if c.Kind == "segmentation" && c.Status == "ok" {
				base[k] = c.USD
				add(LLMRow{Baseline: true, Note: "current segmenter · Google direct, the run's own call", LLMResult: &LLMResult{
					Model: c.Model, Label: c.Model, Vendor: "Google", Source: k, Status: "done",
					Fresh: c.Prompt, Out: c.Out, USD: c.USD, Ms: c.Ms, Segments: e.Segments, Summary: e.Summary}})
			}
		}
	}
	for _, x := range r.LLM {
		if x.Source != llmSource {
			continue
		}
		m, _ := findModel(x.Model)
		row := LLMRow{LLMResult: x, Note: m.Note}
		if b := base[x.Source]; b > 0 && x.Status == "done" {
			switch q := x.USD / b; {
			case q == 0:
				row.VsBase = "free"
			case q < 1:
				row.VsBase = fmt.Sprintf("%.0f× cheaper", 1/q)
			default:
				row.VsBase = fmt.Sprintf("%.1f× pricier", q)
			}
		}
		if x.Status == "pending" || x.Status == "running" {
			v.LLMRunning = true
		}
		add(row)
	}
	var max float64
	for _, row := range v.LLMRows {
		max = math.Max(max, row.USD)
	}
	for i := range v.LLMRows {
		if max > 0 {
			v.LLMRows[i].CostPct = v.LLMRows[i].USD / max * 100
		}
		x := v.LLMRows[i]
		if x.Baseline || x.Status != "done" || len(x.Segments) == 0 {
			continue
		}
		l := Lane{Engine: "llm", Title: x.Label}
		for _, s := range x.Segments {
			l.Blocks = append(l.Blocks, Block{
				Left: pct(s.Start, r.Dur), Width: math.Max(0.4, pct(s.End-s.Start, r.Dur)),
				Label: s.Topic, Color: colorOf(s.Topic), Start: s.Start,
				Tip: fmt.Sprintf("%s · %s – %s", s.Topic, clockStr(s.Start), clockStr(s.End)),
			})
		}
		v.Lanes = append(v.Lanes, l)
	}
	for _, j := range r.Judges {
		if j.Source == llmSource {
			v.Judges = append(v.Judges, j)
		}
	}
	for _, j := range r.Judges {
		if j.Status == "running" {
			v.LLMRunning = true
		}
	}
	if v.LLMRunning {
		v.Running = true
	}
}

func clockStr(s float64) string {
	t := int(s + 0.5)
	return fmt.Sprintf("%02d:%02d", t/60, t%60)
}
