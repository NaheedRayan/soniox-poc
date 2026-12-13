package main

import (
	"fmt"
	"math"
	"math/rand"
	"net/http"
	"sort"
	"strings"
	"unicode"
)

// ---- free, deterministic checks ---------------------------------------------

// Quality is what can be checked without another model: does the output use
// the expected topics, tile the class without holes, quote the transcript from
// the right moment, and follow the summary instructions.
type Quality struct {
	TopicsHit, TopicsTotal int
	Missing                []string
	Extra                  int     // segments whose topic matches no expected topic
	Coverage               float64 // % of the clip inside some segment
	OverlapSec, MaxGapSec  float64
	OutOfOrder             int
	Grounded               float64 // % of segment-text words found in the transcript near that time
	HasGrounded            bool
	BoundaryDrift          float64 // mean seconds from each boundary to the nearest baseline boundary
	HasDrift               bool
	SumWords, SumParas     int
	SumBengali             float64 // % of summary letters in Bengali script
}

// norm keeps letters, marks and digits so "ভিটামিন ই, কে" and "ভিটামিন ই/কে" compare equal.
func norm(s string) string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		if unicode.IsLetter(r) || unicode.IsMark(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
		}
	}
	return b.String()
}

func wordSet(s string) map[string]bool {
	m := map[string]bool{}
	for _, w := range strings.Fields(s) {
		if n := norm(w); n != "" {
			m[n] = true
		}
	}
	return m
}

func boundaries(segs []Segment) []float64 {
	var out []float64
	for i, s := range segs {
		if i > 0 {
			out = append(out, s.Start)
		}
	}
	return out
}

func measure(segs []Segment, summary string, entries []Entry, topics []string, dur float64, ref []Segment) Quality {
	var q Quality

	// Expected topics: one counts as found when its name is inside some
	// segment's topic, so a merged "ভিটামিন বি ও ভিটামিন সি" finds both.
	q.TopicsTotal = len(topics)
	for _, t := range topics {
		nt, hit := norm(t), false
		for _, s := range segs {
			if strings.Contains(norm(s.Topic), nt) {
				hit = true
				break
			}
		}
		if hit {
			q.TopicsHit++
		} else {
			q.Missing = append(q.Missing, strings.TrimSpace(t))
		}
	}
	for _, s := range segs {
		ns, any := norm(s.Topic), false
		for _, t := range topics {
			any = any || strings.Contains(ns, norm(t))
		}
		if !any {
			q.Extra++
		}
	}

	// Timeline shape.
	sorted := append([]Segment(nil), segs...)
	for i := 1; i < len(segs); i++ {
		if segs[i].Start < segs[i-1].Start {
			q.OutOfOrder++
		}
	}
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Start < sorted[j].Start })
	var covered, reach float64
	for i, s := range sorted {
		if s.End <= s.Start {
			continue
		}
		gapFrom := reach
		if i == 0 {
			gapFrom = 0
		}
		if s.Start > gapFrom {
			q.MaxGapSec = math.Max(q.MaxGapSec, s.Start-gapFrom)
		}
		if s.Start < reach {
			q.OverlapSec += math.Min(reach, s.End) - s.Start
		}
		lo := math.Max(s.Start, reach)
		if s.End > lo {
			covered += s.End - lo
		}
		reach = math.Max(reach, s.End)
	}
	if dur > 0 {
		q.MaxGapSec = math.Max(q.MaxGapSec, dur-reach)
		q.Coverage = math.Min(100, covered/dur*100)
	}

	// Grounding: the prompt asks for each segment's full text, so its words
	// should be transcript words from that window (±15s of slack).
	var hit, total int
	for _, s := range segs {
		var window strings.Builder
		for _, e := range entries {
			if e.End >= s.Start-15 && e.Start <= s.End+15 {
				window.WriteString(e.Text + " ")
			}
		}
		ws := wordSet(window.String())
		for _, w := range strings.Fields(s.Text) {
			if n := norm(w); n != "" {
				total++
				if ws[n] {
					hit++
				}
			}
		}
	}
	if total > 0 {
		q.Grounded, q.HasGrounded = float64(hit)/float64(total)*100, true
	}

	// Boundary agreement with the baseline, independent of how topics are named.
	if rb, mb := boundaries(ref), boundaries(segs); len(rb) > 0 && len(mb) > 0 {
		var sum float64
		for _, b := range mb {
			best := math.Inf(1)
			for _, x := range rb {
				best = math.Min(best, math.Abs(b-x))
			}
			sum += best
		}
		q.BoundaryDrift, q.HasDrift = sum/float64(len(mb)), true
	}

	// Summary: the prompt asks for 3-5 paragraphs in Bengali.
	q.SumWords = len(strings.Fields(summary))
	for _, p := range strings.Split(strings.ReplaceAll(summary, "\r", ""), "\n") {
		if strings.TrimSpace(p) != "" {
			q.SumParas++
		}
	}
	var bn, letters int
	for _, r := range summary {
		if unicode.IsLetter(r) || unicode.IsMark(r) {
			letters++
			if r >= 0x0980 && r <= 0x09FF {
				bn++
			}
		}
	}
	if letters > 0 {
		q.SumBengali = float64(bn) / float64(letters) * 100
	}
	return q
}

// ---- blind LLM judge ----------------------------------------------------------

type JudgeItem struct {
	Key          string `json:"key"` // row model id
	Label        string `json:"label"`
	Blind        string `json:"blind"` // letter the judge saw
	Segmentation int    `json:"segmentation"`
	Faithfulness int    `json:"faithfulness"`
	Coverage     int    `json:"coverage"`
	Language     int    `json:"language"`
	Overall      int    `json:"overall"`
	Rank         int    `json:"rank"`
	Note         string `json:"note"`
}

// JudgeRun is one judge model grading every finished output for one
// transcript in a single call, so all candidates are scored on one scale.
type JudgeRun struct {
	Source     string      `json:"source"`
	Judge      string      `json:"judge"`
	JudgeLabel string      `json:"judge_label"`
	Status     string      `json:"status"`
	Err        string      `json:"err,omitempty"`
	USD        float64     `json:"usd"`
	Ms         int64       `json:"ms"`
	Items      []JudgeItem `json:"items"`
}

const judgePrompt = `You are grading automatic topic segmentation and summaries of a Bengali (বাংলা) school class recording. Several systems produced outputs from the SAME transcript. They are labelled with letters only; judge each on its merits.

## Class
- Class: %s · Subject: %s · Chapter: %s
- Expected topics (the class may also contain other material, e.g. a recap): %s
- Duration: %s

## Transcript
%s

## Candidates
%s

## How to grade
Score every candidate 1-5 (5 = best) on:
- "segmentation": boundaries fall where the teacher actually changes topic; topic names describe the content; expected topics are found where they are taught; no invented, overlapping or missing stretches.
- "faithfulness": every statement in the summary is supported by the transcript; no hallucinated facts, examples or numbers.
- "coverage": the summary covers the main things taught, in proportion to time spent.
- "language": natural, correct Bengali suitable for students; 3-5 paragraphs as asked.
- "overall": your overall judgement of usefulness for a student reviewing this class.
Give "note": one English sentence naming the most important problem (or "no significant problems").
Then give "ranking": all letters best first.

Return ONLY valid JSON:
{"candidates":[{"label":"A","segmentation":4,"faithfulness":5,"coverage":3,"language":4,"overall":4,"note":"..."}],"ranking":["A","B"]}
`

func clockLong(s float64) string {
	t := int(s + 0.5)
	return fmt.Sprintf("%d:%02d:%02d", t/3600, t/60%60, t%60)
}

func (a *App) createJudge(w http.ResponseWriter, req *http.Request) {
	id := req.PathValue("id")
	r := a.st.get(id)
	if r == nil {
		http.NotFound(w, req)
		return
	}
	if a.oc == nil {
		http.Error(w, "OPENCODE_API_KEY is not set", http.StatusBadRequest)
		return
	}
	req.ParseForm()
	source, judge := llmSource, req.FormValue("judge")
	jm, ok := findModel(judge)
	e := r.Engines[source]
	if !ok || e == nil || len(e.Entries) == 0 {
		http.Error(w, "pick a transcript and a judge model", http.StatusBadRequest)
		return
	}
	var cands []LLMRow
	for _, row := range buildView(r).LLMRows {
		if row.Source == source && row.Status == "done" && len(row.Segments) > 0 {
			cands = append(cands, row)
		}
	}
	if len(cands) < 1 {
		http.Error(w, "no finished outputs for that transcript yet", http.StatusBadRequest)
		return
	}
	a.st.mutate(id, func(r *Run) {
		keep := r.Judges[:0]
		for _, j := range r.Judges {
			if !(j.Source == source && j.Judge == judge) {
				keep = append(keep, j)
			}
		}
		r.Judges = append(keep, &JudgeRun{Source: source, Judge: judge, JudgeLabel: jm.Label, Status: "running"})
	})
	go a.runJudge(id, source, jm, cands)
	http.Redirect(w, req, "/runs/"+id+"#quality", http.StatusSeeOther)
}

func (a *App) runJudge(id, source string, jm ocModel, cands []LLMRow) {
	r := a.st.get(id)
	e := r.Engines[source]

	var tr strings.Builder
	for _, en := range e.Entries {
		fmt.Fprintf(&tr, "[%s] %s\n", clockStr(en.Start), en.Text)
	}
	// Shuffle so position and vendor never line up with a letter.
	order := rand.Perm(len(cands))
	items := make([]JudgeItem, len(cands))
	var cb strings.Builder
	for pos, i := range order {
		c := cands[i]
		letter := string(rune('A' + pos))
		items[pos] = JudgeItem{Key: c.Model, Label: c.Label, Blind: letter}
		fmt.Fprintf(&cb, "### Candidate %s\nSegments:\n", letter)
		for _, s := range c.Segments {
			fmt.Fprintf(&cb, "- %s–%s | %s\n", clockStr(s.Start), clockStr(s.End), s.Topic)
		}
		fmt.Fprintf(&cb, "Summary:\n%s\n\n", strings.TrimSpace(c.Summary))
	}
	prompt := fmt.Sprintf(judgePrompt, r.Meta.Klass, r.Meta.Subject, r.Meta.Chapter,
		strings.Join(r.Meta.Topics, ", "), clockLong(r.Dur), tr.String(), cb.String())

	text, u, ms, err := a.oc.generate(jm, prompt)
	var out struct {
		Candidates []struct {
			Label        string `json:"label"`
			Segmentation int    `json:"segmentation"`
			Faithfulness int    `json:"faithfulness"`
			Coverage     int    `json:"coverage"`
			Language     int    `json:"language"`
			Overall      int    `json:"overall"`
			Note         string `json:"note"`
		} `json:"candidates"`
		Ranking []string `json:"ranking"`
	}
	if err == nil {
		if perr := parseJSONObject(text, &out); perr != nil {
			err = fmt.Errorf("unparseable reply: %v", perr)
		}
	}
	if err == nil {
		for _, c := range out.Candidates {
			for k := range items {
				if items[k].Blind == strings.TrimSpace(c.Label) {
					it := &items[k]
					it.Segmentation, it.Faithfulness, it.Coverage, it.Language, it.Overall, it.Note =
						c.Segmentation, c.Faithfulness, c.Coverage, c.Language, c.Overall, c.Note
				}
			}
		}
		for rank, l := range out.Ranking {
			for k := range items {
				if items[k].Blind == strings.TrimSpace(l) {
					items[k].Rank = rank + 1
				}
			}
		}
		sort.SliceStable(items, func(i, j int) bool {
			ri, rj := items[i].Rank, items[j].Rank
			if ri == 0 {
				ri = 1 << 20
			}
			if rj == 0 {
				rj = 1 << 20
			}
			return ri < rj
		})
	}
	a.st.mutate(id, func(r *Run) {
		for _, j := range r.Judges {
			if j.Source == source && j.Judge == jm.ID {
				j.USD, j.Ms = jm.cost(u), ms
				if err != nil {
					j.Status, j.Err = "error", err.Error()
					return
				}
				j.Status, j.Items = "done", items
			}
		}
	})
}
