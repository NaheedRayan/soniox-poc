package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

type Gemini struct {
	key string
	hc  *http.Client
}

func newGemini(key string) *Gemini {
	return &Gemini{key: key, hc: &http.Client{Timeout: 5 * time.Minute}}
}

// USD per million tokens, copied from anubadok/app/scripts/seed_pricing.py.
// Audio is priced the same as text for these models.
type rate struct{ in, out, inHigh, outHigh float64 }

var rates = map[string]rate{
	"gemini-3.1-pro-preview": {2, 12, 4, 18},
	"gemini-2.5-pro":         {1.25, 10, 2.5, 15},
	"gemini-3.6-flash":       {0.75, 3.75, 0.75, 3.75}, // until 2026-12-31; 1.50/7.50 after
}

type usage struct{ Prompt, Audio, Out int }

func costUSD(model string, u usage) float64 {
	r, ok := rates[model]
	if !ok {
		return 0
	}
	in, out := r.in, r.out
	if u.Prompt > 200_000 {
		in, out = r.inHigh, r.outHigh
	}
	return float64(u.Prompt)*in/1e6 + float64(u.Out)*out/1e6
}

type genResp struct {
	Candidates []struct {
		Content struct {
			Parts []struct {
				Text string `json:"text"`
			} `json:"parts"`
		} `json:"content"`
	} `json:"candidates"`
	Usage struct {
		Prompt  int `json:"promptTokenCount"`
		Cand    int `json:"candidatesTokenCount"`
		Thought int `json:"thoughtsTokenCount"`
		Details []struct {
			Modality string `json:"modality"`
			Count    int    `json:"tokenCount"`
		} `json:"promptTokensDetails"`
	} `json:"usageMetadata"`
	Error *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

func (g *Gemini) generate(model string, parts []map[string]any) (string, usage, int64, error) {
	body, _ := json.Marshal(map[string]any{
		"contents":         []any{map[string]any{"role": "user", "parts": parts}},
		"generationConfig": map[string]any{"responseMimeType": "application/json"},
	})
	url := "https://generativelanguage.googleapis.com/v1beta/models/" + model + ":generateContent"
	req, _ := http.NewRequest("POST", url, bytes.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-goog-api-key", g.key)
	t0 := time.Now()
	resp, err := g.hc.Do(req)
	if err != nil {
		return "", usage{}, 0, err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	ms := time.Since(t0).Milliseconds()
	var gr genResp
	if err := json.Unmarshal(b, &gr); err != nil {
		return "", usage{}, ms, fmt.Errorf("gemini: bad response (%d): %.200s", resp.StatusCode, b)
	}
	if gr.Error != nil {
		return "", usage{}, ms, fmt.Errorf("gemini %d: %s", gr.Error.Code, gr.Error.Message)
	}
	u := usage{Prompt: gr.Usage.Prompt, Out: gr.Usage.Cand + gr.Usage.Thought}
	for _, d := range gr.Usage.Details {
		if d.Modality == "AUDIO" {
			u.Audio += d.Count
		}
	}
	if len(gr.Candidates) == 0 || len(gr.Candidates[0].Content.Parts) == 0 {
		return "", u, ms, fmt.Errorf("gemini: empty candidate")
	}
	return gr.Candidates[0].Content.Parts[0].Text, u, ms, nil
}

func parseLoose(text string, v any) error {
	t := strings.TrimSpace(text)
	t = strings.TrimPrefix(t, "```json")
	t = strings.TrimPrefix(t, "```")
	t = strings.TrimSuffix(t, "```")
	return json.Unmarshal([]byte(strings.TrimSpace(t)), v)
}

type gEntry struct {
	Text    string  `json:"text"`
	Start   float64 `json:"start_time"`
	End     float64 `json:"end_time"`
	Speaker string  `json:"speaker"`
}

const chunkPrompt = `You are an expert audio transcription assistant. You will receive a short audio clip (under 60 seconds) from a Bengali (বাংলা) class recording.

## Class Context
- Class Name: %s
- Subject: %s
- Chapter: %s

## Instructions
Transcribe this audio clip. Each entry must have:
- ` + "`text`" + `: The transcribed text in the original language (Bengali).
- ` + "`start_time`" + `: Start time in total elapsed seconds from the beginning of this clip (float, 0.0 to ~%.0f).
- ` + "`end_time`" + `: End time in total elapsed seconds from the beginning of this clip (float).

This clip is approximately %.0f seconds long. All timestamps must be between 0 and %.0f.
Timestamps must be chronologically ordered. ` + "`end_time`" + ` must be strictly greater than ` + "`start_time`" + `.

## Output Format
Return ONLY valid JSON:
` + "```json" + `
{
  "transcript": [
    {"text": "...", "start_time": 0.0, "end_time": 4.5}
  ]
}
` + "```" + `
`

// transcribeChunk is one chunk, retried in place like anubadok does (3 tries).
// Every attempt, failed or not, comes back as a Call so cost includes waste.
func (g *Gemini) transcribeChunk(model, path string, idx int, dur float64, m ClassMeta) ([]Entry, []Call, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	prompt := fmt.Sprintf(chunkPrompt, m.Title, m.Subject, m.Chapter, dur, dur, dur)
	parts := []map[string]any{
		{"text": prompt},
		{"inline_data": map[string]any{"mime_type": "audio/mp3", "data": base64.StdEncoding.EncodeToString(raw)}},
	}
	var calls []Call
	var lastErr error
	for attempt := 1; attempt <= 3; attempt++ {
		text, u, ms, err := g.generate(model, parts)
		c := Call{Kind: "chunk", Model: model, Idx: idx, Attempt: attempt, Prompt: u.Prompt, Audio: u.Audio, Out: u.Out, USD: costUSD(model, u), Ms: ms}
		if err == nil {
			var wrap struct {
				Transcript []gEntry `json:"transcript"`
			}
			var list []gEntry
			if perr := parseLoose(text, &wrap); perr != nil {
				if perr2 := parseLoose(text, &list); perr2 != nil {
					err = fmt.Errorf("unparseable JSON: %v", perr)
				} else {
					wrap.Transcript = list
				}
			}
			if err == nil {
				c.Status = "ok"
				calls = append(calls, c)
				out := make([]Entry, 0, len(wrap.Transcript))
				for _, e := range wrap.Transcript {
					if strings.TrimSpace(e.Text) == "" {
						continue
					}
					out = append(out, Entry{Text: strings.TrimSpace(e.Text), Start: clamp(e.Start, 0, dur), End: clamp(e.End, 0, dur), Speaker: e.Speaker})
				}
				return out, calls, nil
			}
		}
		c.Status, c.Err = "error", err.Error()
		calls = append(calls, c)
		lastErr = err
	}
	return nil, calls, lastErr
}

const segPrompt = `You are an expert transcript analysis assistant. You will receive the full transcript of a Bengali (বাংলা) class recording as JSON.

## Class Context
- Class Name: %s
- Subject: %s
- Chapter: %s
- Expected Topics: %s

## Full Transcript
` + "```json" + `
%s
` + "```" + `

## Instructions

1. **Segment** the transcript into topic blocks matching the Expected Topics. Each segment should have:
   - ` + "`topic`" + `: The topic name.
   - ` + "`start_time`" + `: Start time in total seconds (float).
   - ` + "`end_time`" + `: End time in total seconds (float).
   - ` + "`text`" + `: Full concatenated text of the segment.

2. **Summarize** the entire recording in 3-5 paragraphs. Write the summary in Bengali.

## Audio Duration
This recording is approximately **%.0f seconds** long. All segment timestamps must fall between 0 and %.0f.

## Output Format
Return ONLY valid JSON:
` + "```json" + `
{
  "segments": [
    {"topic": "...", "start_time": 0.0, "end_time": 240.5, "text": "..."}
  ],
  "summary": "..."
}
` + "```" + `
`

type gSeg struct {
	Topic string  `json:"topic"`
	Start float64 `json:"start_time"`
	End   float64 `json:"end_time"`
	Text  string  `json:"text"`
}

// segment is the same text-only Gemini call anubadok makes after transcription.
// It is identical for both engines, so any difference in the timeline comes
// from the transcript it was fed.
func (g *Gemini) segment(model string, entries []Entry, m ClassMeta, dur float64) ([]Segment, string, Call, error) {
	type je struct {
		Text  string  `json:"text"`
		Start float64 `json:"start_time"`
		End   float64 `json:"end_time"`
	}
	list := make([]je, len(entries))
	for i, e := range entries {
		list[i] = je{e.Text, e.Start, e.End}
	}
	tj, _ := json.MarshalIndent(list, "", "  ")
	prompt := fmt.Sprintf(segPrompt, m.Title, m.Subject, m.Chapter, strings.Join(m.Topics, ", "), tj, dur, dur)
	text, u, ms, err := g.generate(model, []map[string]any{{"text": prompt}})
	c := Call{Kind: "segmentation", Model: model, Idx: -1, Attempt: 1, Prompt: u.Prompt, Out: u.Out, USD: costUSD(model, u), Ms: ms}
	if err != nil {
		c.Status, c.Err = "error", err.Error()
		return nil, "", c, err
	}
	var out struct {
		Segments []gSeg `json:"segments"`
		Summary  string `json:"summary"`
	}
	if err := parseLoose(text, &out); err != nil {
		c.Status, c.Err = "error", err.Error()
		return nil, "", c, err
	}
	c.Status = "ok"
	segs := make([]Segment, len(out.Segments))
	for i, s := range out.Segments {
		segs[i] = Segment{Topic: s.Topic, Start: clamp(s.Start, 0, dur), End: clamp(s.End, 0, dur), Text: s.Text}
	}
	return segs, out.Summary, c, nil
}

func clamp(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
