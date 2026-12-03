package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

func probeDuration(path string) float64 {
	out, err := exec.Command("ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path).Output()
	if err != nil {
		return 0
	}
	f, _ := strconv.ParseFloat(strings.TrimSpace(string(out)), 64)
	return f
}

func words(entries []Entry) int {
	n := 0
	for _, e := range entries {
		n += len(strings.Fields(e.Text))
	}
	return n
}

// makeClip cuts [from, from+length) out of src without re-encoding.
func makeClip(src, dst string, from, length float64) error {
	args := []string{"-nostdin", "-loglevel", "error", "-y"}
	if from > 0 {
		args = append(args, "-ss", fmt.Sprint(from))
	}
	args = append(args, "-i", src)
	if length > 0 {
		args = append(args, "-t", fmt.Sprint(length))
	}
	args = append(args, "-c", "copy", dst)
	if out, err := exec.Command("ffmpeg", args...).CombinedOutput(); err != nil {
		return fmt.Errorf("ffmpeg clip: %v: %s", err, out)
	}
	return nil
}

func (a *App) execute(id string) {
	r := a.st.get(id)
	dir := a.st.runDir(id)
	clip := filepath.Join(dir, "clip.mp3")

	a.st.mutate(id, func(r *Run) { r.Stage = "cutting the clip" })
	if err := makeClip(filepath.Join("samples", r.Meta.Audio), clip, r.ClipFrom, r.Dur); err != nil {
		a.st.mutate(id, func(r *Run) { r.Err, r.Done = err.Error(), true })
		return
	}
	dur := probeDuration(clip)
	a.st.mutate(id, func(r *Run) { r.Dur, r.Media, r.Stage = dur, "clip.mp3", "running engines" })

	var wg sync.WaitGroup
	if e := r.Engines["soniox"]; e.Enabled {
		wg.Add(1)
		go func() { defer wg.Done(); a.runSoniox(id, clip, dur) }()
	}
	if e := r.Engines["gemini"]; e.Enabled {
		wg.Add(1)
		go func() { defer wg.Done(); a.runGemini(id, clip, dur, dir) }()
	}
	wg.Wait()
	a.st.mutate(id, func(r *Run) { r.Done, r.Stage = true, "finished" })
}

func (a *App) setEngine(id, key string, f func(e *Engine)) {
	a.st.mutate(id, func(r *Run) { f(r.Engines[key]) })
}

func (a *App) fail(id, key string, err error) {
	a.setEngine(id, key, func(e *Engine) { e.Status, e.Err, e.Stage = "error", err.Error(), "failed" })
}

// segmentFor runs the shared Gemini segmentation call over an engine's transcript.
func (a *App) segmentFor(id, key string, entries []Entry, dur float64) {
	if a.gm == nil {
		a.setEngine(id, key, func(e *Engine) { e.Stage = "no GEMINI_API_KEY - segmentation skipped" })
		return
	}
	r := a.st.get(id)
	a.setEngine(id, key, func(e *Engine) { e.Stage, e.Progress = "segmenting and summarising", 90 })
	t0 := time.Now()
	segs, sum, call, err := a.gm.segment(a.cfg.GeminiSegmentModel, entries, r.Meta, dur)
	ms := time.Since(t0).Milliseconds()
	a.setEngine(id, key, func(e *Engine) {
		e.Calls = append(e.Calls, call)
		e.SegmentUSD, e.SegmentMs = call.USD, ms
		if err != nil {
			e.Err = "segmentation: " + err.Error()
			return
		}
		e.Segments, e.Summary = segs, sum
	})
}

func (a *App) runSoniox(id, clip string, dur float64) {
	key := "soniox"
	r := a.st.get(id)
	a.setEngine(id, key, func(e *Engine) { e.Status, e.Stage, e.Progress = "running", "starting", 5 })
	if a.sx == nil {
		a.fail(id, key, fmt.Errorf("SONIOX_API_KEY is not set"))
		return
	}
	ctx := fmt.Sprintf("Bengali (Bangladesh) school class recording. %s, %s. Class: %s. Chapter: %s. Topics: %s.",
		r.Meta.Klass, r.Meta.Subject, r.Meta.Title, r.Meta.Chapter, strings.Join(r.Meta.Topics, ", "))
	res, err := a.sx.Transcribe(clip, ctx, r.Diarize, func(s string) {
		a.setEngine(id, key, func(e *Engine) { e.Stage, e.Progress = s, 40 })
	})
	if err != nil {
		a.fail(id, key, err)
		return
	}
	entries := tokensToEntries(res.Tokens)
	audioSec := dur
	if res.AudioMs > 0 {
		audioSec = float64(res.AudioMs) / 1000
	}
	a.setEngine(id, key, func(e *Engine) {
		e.Entries = entries
		e.TranscribeMs = res.UploadMs + res.ProcessMs
		e.TranscribeUSD = audioSec / 3600 * a.cfg.SonioxUSDPerHour
		e.Model = a.cfg.SonioxModel
		e.Progress = 85
	})
	a.segmentFor(id, key, entries, dur)
	a.setEngine(id, key, func(e *Engine) { e.Status, e.Stage, e.Progress = "done", "done", 100 })
}

func (a *App) runGemini(id, clip string, dur float64, dir string) {
	key := "gemini"
	r := a.st.get(id)
	a.setEngine(id, key, func(e *Engine) { e.Status, e.Stage, e.Progress = "running", "splitting audio into 55s chunks", 3 })
	if a.gm == nil {
		a.fail(id, key, fmt.Errorf("GEMINI_API_KEY is not set"))
		return
	}
	model := a.cfg.GeminiTranscribeModel
	pattern := filepath.Join(dir, "chunk_%03d.mp3")
	if out, err := exec.Command("ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", clip, "-f", "segment",
		"-segment_time", "55", "-c", "copy", "-reset_timestamps", "1", pattern).CombinedOutput(); err != nil {
		a.fail(id, key, fmt.Errorf("split: %v: %s", err, out))
		return
	}
	chunks, _ := filepath.Glob(filepath.Join(dir, "chunk_*.mp3"))
	sort.Strings(chunks)
	defer func() {
		for _, c := range chunks {
			os.Remove(c)
		}
	}()
	n := len(chunks)
	offsets, durs := make([]float64, n), make([]float64, n)
	cum := 0.0
	for i, c := range chunks {
		d := probeDuration(c)
		if d == 0 {
			d = 55
		}
		offsets[i], durs[i] = cum, d
		cum += d
	}

	t0 := time.Now()
	results := make([][]Entry, n)
	var mu sync.Mutex
	var allCalls []Call
	var failures []string
	done := 0
	sem := make(chan struct{}, 10)
	var wg sync.WaitGroup
	for i := range chunks {
		wg.Add(1)
		sem <- struct{}{}
		go func(i int) {
			defer wg.Done()
			defer func() { <-sem }()
			ents, calls, err := a.gm.transcribeChunk(model, chunks[i], i, durs[i], r.Meta)
			mu.Lock()
			defer mu.Unlock()
			allCalls = append(allCalls, calls...)
			if err != nil {
				failures = append(failures, fmt.Sprintf("chunk %d: %v", i, err))
			} else {
				for k := range ents {
					ents[k].Start = round2(ents[k].Start + offsets[i])
					ents[k].End = round2(ents[k].End + offsets[i])
				}
				results[i] = ents
			}
			done++
			p, note := 3+done*80/n, fmt.Sprintf("%d of %d chunks", done, n)
			if len(failures) > 0 {
				note += fmt.Sprintf(" · %d failed", len(failures))
			}
			a.setEngine(id, key, func(e *Engine) { e.Progress, e.Stage = p, note })
		}(i)
	}
	wg.Wait()

	var spend float64
	for _, c := range allCalls {
		spend += c.USD
	}
	ms := time.Since(t0).Milliseconds()
	if len(failures) > 0 {
		a.setEngine(id, key, func(e *Engine) { e.Calls, e.TranscribeUSD, e.TranscribeMs, e.Model = allCalls, spend, ms, model })
		a.fail(id, key, fmt.Errorf("%d of %d chunks failed; first: %s", len(failures), n, failures[0]))
		return
	}
	var entries []Entry
	for _, e := range results {
		entries = append(entries, e...)
	}
	a.setEngine(id, key, func(e *Engine) {
		e.Entries, e.Calls, e.TranscribeUSD, e.TranscribeMs, e.Model = entries, allCalls, spend, ms, model
	})
	a.segmentFor(id, key, entries, dur)
	a.setEngine(id, key, func(e *Engine) { e.Status, e.Stage, e.Progress = "done", "done", 100 })
}
