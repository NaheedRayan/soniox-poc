package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"
)

// OpenCode is one key in front of many providers. Each model is served on
// the API shape of its vendor, so there is one small adapter per shape.
//
// Two plans, two catalogs:
//   - go  (default): the subscription. Models, prices and base URLs are read
//     live from {base}/go/v1/models at startup. Usage counts against the
//     plan's allowance, priced at the catalog's per-token rates.
//   - zen: pay-as-you-go from a prepaid balance; a fixed list below.
//
// OPENCODE_BASE_URL overrides the host (tests, or a proxy).
var opencodeBase = env("OPENCODE_BASE_URL", "https://opencode.ai/inference")

type apiShape string

const (
	shapeChat      apiShape = "chat"      // OpenAI chat/completions
	shapeResponses apiShape = "responses" // OpenAI Responses
	shapeMessages  apiShape = "messages"  // Anthropic Messages
	shapeGemini    apiShape = "gemini"    // Google generateContent
)

// ocModel prices are USD per 1M tokens. Tier* applies when the prompt is
// over TierAt tokens.
type ocModel struct {
	ID, Label, Vendor    string
	Shape                apiShape
	In, Out, Cached, CWr float64
	TierAt               int
	TierIn, TierOut      float64
	TierCached, TierCWr  float64
	Note                 string

	BaseURL string            // API base for this model's shape, e.g. .../openai/v1
	Peak    []json.RawMessage // catalog multipliers, e.g. 2x at peak hours

	// Provider is "google" for models called on Google's own API with
	// GEMINI_API_KEY; empty means OpenCode. APIName is the name the API
	// expects when ID carries a prefix to keep the two apart.
	Provider string
	APIName  string
}

func (m ocModel) api() string {
	if m.APIName != "" {
		return m.APIName
	}
	return m.ID
}

const googleBase = "https://generativelanguage.googleapis.com/v1beta"

// googleModels are Gemini models called directly on Google with the run's
// Gemini key. Paid-tier standard prices from aistudio.google.com/docs/pricing
// (read 2026-12-13); only models with a published price are listed.
func googleModels(now time.Time) []ocModel {
	promo := now.Before(time.Date(2027, 1, 1, 0, 0, 0, 0, time.UTC))
	flash := func(id, label string) ocModel {
		m := ocModel{ID: id, Label: label, In: 1.50, Out: 7.50, Cached: 0.15, Note: "list price from 2027-01-01"}
		if promo {
			m.In, m.Out, m.Cached, m.Note = 0.75, 3.75, 0.075, "lower price until 2026-12-31, then 1.50/7.50"
		}
		return m
	}
	list := []ocModel{
		{ID: "gemini-2.5-flash-lite", Label: "Gemini 2.5 Flash-Lite", In: 0.10, Out: 0.40, Cached: 0.01},
		{ID: "gemini-3.1-flash-lite", Label: "Gemini 3.1 Flash Lite", In: 0.25, Out: 1.50, Cached: 0.025},
		{ID: "gemini-3.5-flash-lite", Label: "Gemini 3.5 Flash Lite", In: 0.30, Out: 2.50, Cached: 0.03},
		{ID: "gemini-3-flash-preview", Label: "Gemini 3 Flash Preview", In: 0.50, Out: 3.00, Cached: 0.05},
		flash("gemini-3.6-flash", "Gemini 3.6 Flash"),
		flash("gemini-3.8-flash", "Gemini 3.8 Flash"),
		{ID: "gemini-4-hydrogen", Label: "Gemini 4 Hydrogen", In: 1.50, Out: 7.50, Cached: 0.075},
		{ID: "gemini-3.1-pro-preview", Label: "Gemini 3.1 Pro Preview", In: 2, Out: 12, Cached: 0.20,
			TierAt: 200_000, TierIn: 4, TierOut: 18, TierCached: 0.40, Note: "the current segmenter: a rerun shows run-to-run variation"},
		{ID: "gemini-4-neon", Label: "Gemini 4 Neon", In: 3, Out: 15, Cached: 0.15},
		{ID: "gemini-4-carbon", Label: "Gemini 4 Carbon", In: 4, Out: 20, Cached: 0.20},
	}
	for i := range list {
		m := &list[i]
		m.APIName, m.ID = m.ID, "google/"+m.ID
		m.Vendor, m.Provider, m.Shape, m.BaseURL = "Google direct", "google", shapeGemini, googleBase
	}
	return list
}

// ocModels is what the form offers. zenModels by default; replaced by the
// live Go catalog at startup when the plan is go.
var ocModels = zenModels

// zenModels: prices from https://opencode.ai/docs/zen/ (read 2026-12-13).
var zenModels = []ocModel{
	{ID: "gemini-3.6-flash", Label: "Gemini 3.6 Flash", Vendor: "Google", Shape: shapeGemini, In: 0.75, Out: 3.75, Cached: 0.075, Note: "50% promo until 2026-12-31, then 1.50/7.50"},
	{ID: "gemini-3.5-flash-lite", Label: "Gemini 3.5 Flash Lite", Vendor: "Google", Shape: shapeGemini, In: 0.30, Out: 2.50, Cached: 0.03},
	{ID: "gemini-4-hydrogen", Label: "Gemini 4 Hydrogen", Vendor: "Google", Shape: shapeGemini, In: 1.50, Out: 7.50, Cached: 0.075},
	{ID: "gemini-4-argon", Label: "Gemini 4 Argon", Vendor: "Google", Shape: shapeGemini, In: 4, Out: 20, Cached: 0.20},
	{ID: "claude-haiku-5-5", Label: "Claude Haiku 5.5", Vendor: "Anthropic", Shape: shapeMessages, In: 0.10, Out: 0.50, Cached: 0.01, CWr: 0.125,
		TierAt: 100_000, TierIn: 0.50, TierOut: 2.50, TierCached: 0.05, TierCWr: 0.625},
	{ID: "claude-sonnet-5-5", Label: "Claude Sonnet 5.5", Vendor: "Anthropic", Shape: shapeMessages, In: 2, Out: 10, Cached: 0.10, CWr: 2.50},
	{ID: "claude-opus-5-5", Label: "Claude Opus 5.5", Vendor: "Anthropic", Shape: shapeMessages, In: 4, Out: 20, Cached: 0.20, CWr: 5},
	{ID: "gpt-6-luna", Label: "GPT 6 Luna", Vendor: "OpenAI", Shape: shapeResponses, In: 0.10, Out: 0.50, Cached: 0.01, CWr: 0.125,
		TierAt: 272_000, TierIn: 0.20, TierOut: 0.75, TierCached: 0.02, TierCWr: 0.25},
	{ID: "gpt-5.6-luna", Label: "GPT 5.6 Luna", Vendor: "OpenAI", Shape: shapeResponses, In: 0.20, Out: 1.20, Cached: 0.02, CWr: 0.25,
		TierAt: 272_000, TierIn: 0.40, TierOut: 1.80, TierCached: 0.04, TierCWr: 0.50},
	{ID: "gpt-6.2-sol", Label: "GPT 6.2 Sol", Vendor: "OpenAI", Shape: shapeResponses, In: 2, Out: 10, Cached: 0.10, CWr: 2.50,
		TierAt: 272_000, TierIn: 4, TierOut: 15, TierCached: 0.20, TierCWr: 5},
	{ID: "qwen3.8-flash", Label: "Qwen3.8 Flash", Vendor: "Alibaba", Shape: shapeMessages, In: 0.15, Out: 0.47, Cached: 0.016, CWr: 0.20},
	{ID: "qwen3.8-max", Label: "Qwen3.8 Max", Vendor: "Alibaba", Shape: shapeChat, In: 2, Out: 6, Cached: 0.25, CWr: 2.50},
	{ID: "deepseek-v4.1-flash", Label: "DeepSeek V4.1 Flash", Vendor: "DeepSeek", Shape: shapeChat, In: 0.12, Out: 0.48, Cached: 0.0024, Note: "60% off list 0.30/1.20"},
	{ID: "deepseek-v4-pro", Label: "DeepSeek V4 Pro", Vendor: "DeepSeek", Shape: shapeChat, In: 1.74, Out: 3.48, Cached: 0.145},
	{ID: "glm-5.3", Label: "GLM 5.3", Vendor: "Zhipu", Shape: shapeChat, In: 0.56, Out: 1.76, Cached: 0.104, Note: "60% off list 1.40/4.40"},
	{ID: "kimi-k3.1-pro", Label: "Kimi K3.1 Pro", Vendor: "Moonshot", Shape: shapeChat, In: 2, Out: 10, Cached: 0.20, CWr: 2},
	{ID: "minimax-m3", Label: "MiniMax M3", Vendor: "MiniMax", Shape: shapeChat, In: 0.30, Out: 1.20, Cached: 0.06},
	{ID: "mistral-large-4", Label: "Mistral Large 4", Vendor: "Mistral", Shape: shapeChat, In: 0.68, Out: 2.09, Cached: 0.07, Note: "50% off list 1.36/4.18"},
}

// Picked by default on the form when present: cheap and strong models from
// different vendor families.
var ocDefault = map[string]bool{
	"gemini-3.6-flash": true, "claude-haiku-5-5": true, "claude-sonnet-5-5": true,
	"gpt-6-luna": true, "gpt-5.6-luna": true, "deepseek-v4.1-flash": true, "deepseek-v4-pro": true,
	"glm-5.3": true, "qwen3.8-flash": true, "qwen3.7-plus": true, "kimi-k3.1-pro": true, "minimax-m3": true,
	"google/gemini-3.5-flash-lite": true, "google/gemini-3.8-flash": true, "google/gemini-4-hydrogen": true,
}

// Preferred judges, best first; the first one present is preselected.
var judgePrefs = []string{"claude-opus-5-5", "gemini-4-argon", "kimi-k3", "qwen4-max", "gpt-6.2-sol", "glm-5.4"}

func defaultJudge() string {
	for _, id := range judgePrefs {
		if _, ok := findModel(id); ok {
			return id
		}
	}
	if len(ocModels) > 0 {
		return ocModels[0].ID
	}
	return ""
}

func findModel(id string) (ocModel, bool) {
	for _, m := range ocModels {
		if m.ID == id {
			return m, true
		}
	}
	return ocModel{}, false
}

func zenBaseURL(s apiShape) string {
	switch s {
	case shapeChat, shapeResponses:
		return opencodeBase + "/openai/v1"
	case shapeMessages:
		return opencodeBase + "/anthropic/v1"
	case shapeGemini:
		return opencodeBase + "/google/v1beta"
	}
	return ""
}

func init() {
	for i := range zenModels {
		zenModels[i].BaseURL = zenBaseURL(zenModels[i].Shape)
	}
}

// ---- Go catalog ---------------------------------------------------------------

type catPrice struct {
	Price float64 `json:"price"`
	Cache struct {
		Read  float64         `json:"read"`
		Write json.RawMessage `json:"write"` // number, or {"30m":..,"12h":..}
	} `json:"cache"`
	Overrides []struct {
		When struct {
			Context struct {
				Gt int `json:"gt"`
			} `json:"context"`
		} `json:"when"`
		Price float64 `json:"price"`
		Cache struct {
			Read  float64         `json:"read"`
			Write json.RawMessage `json:"write"`
		} `json:"cache"`
	} `json:"overrides"`
}

// cacheWrite takes the shortest-TTL price when the catalog keys it by TTL.
func cacheWrite(raw json.RawMessage) float64 {
	var f float64
	if json.Unmarshal(raw, &f) == nil {
		return f
	}
	var m map[string]float64
	json.Unmarshal(raw, &m)
	for _, k := range []string{"5m", "30m", "1h", "12h"} {
		if v, ok := m[k]; ok {
			return v
		}
	}
	return 0
}

type catModel struct {
	ID     string `json:"id"`
	Name   string `json:"name"`
	Type   string `json:"type"`
	Family string `json:"family"`
	Cost   struct {
		Text struct {
			Input  catPrice `json:"input"`
			Output catPrice `json:"output"`
		} `json:"text"`
		Multipliers []json.RawMessage `json:"multipliers"`
	} `json:"cost"`
	API map[string]struct {
		BaseURL string `json:"base_url"`
	} `json:"api"`
	Recommended string `json:"recommended_api"`
	Go          struct {
		Training       bool `json:"training"`
		LimitedRegions bool `json:"limited_regions"`
	} `json:"go"`
}

// loadGoCatalog reads the plan's model list. Models whose provider trains on
// the data ("contributor" models) are left out: class recordings are not ours
// to donate.
func loadGoCatalog(key string) ([]ocModel, error) {
	req, _ := http.NewRequest("GET", opencodeBase+"/go/v1/models", nil)
	req.Header.Set("Authorization", "Bearer "+key)
	req.Header.Set("User-Agent", "stt-bench-poc/1.0")
	resp, err := (&http.Client{Timeout: 30 * time.Second}).Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode >= 300 {
		return nil, fmt.Errorf("go catalog: %d %.200s", resp.StatusCode, b)
	}
	var cat struct {
		Data []catModel `json:"data"`
	}
	if err := json.Unmarshal(b, &cat); err != nil {
		return nil, err
	}
	byAPI := map[string]apiShape{"chat-completions": shapeChat, "responses": shapeResponses, "messages": shapeMessages, "generate-content": shapeGemini}
	var out []ocModel
	for _, c := range cat.Data {
		if c.Type != "chat" || c.Go.Training {
			continue
		}
		m := ocModel{ID: c.ID, Label: c.Name, Vendor: c.Family, Peak: c.Cost.Multipliers}
		pick := func(api string) bool {
			if a, ok := c.API[api]; ok && a.BaseURL != "" && byAPI[api] != "" {
				m.Shape, m.BaseURL = byAPI[api], strings.TrimRight(a.BaseURL, "/")
				return true
			}
			return false
		}
		// Prefer the recommended API when there is an adapter for it.
		if !pick(c.Recommended) {
			for _, api := range []string{"chat-completions", "messages", "responses", "generate-content"} {
				if pick(api) {
					break
				}
			}
		}
		if m.Shape == "" {
			continue
		}
		in, o := c.Cost.Text.Input, c.Cost.Text.Output
		m.In, m.Out, m.Cached, m.CWr = in.Price, o.Price, in.Cache.Read, cacheWrite(in.Cache.Write)
		if len(in.Overrides) > 0 {
			ov := in.Overrides[0]
			m.TierAt, m.TierIn, m.TierCached, m.TierCWr = ov.When.Context.Gt, ov.Price, ov.Cache.Read, cacheWrite(ov.Cache.Write)
			m.TierOut = o.Price
			if len(o.Overrides) > 0 {
				m.TierOut = o.Overrides[0].Price
			}
		}
		var notes []string
		if m.In == 0 && m.Out == 0 {
			notes = append(notes, "free")
		}
		if len(m.Peak) > 0 {
			notes = append(notes, "2× at weekday peak hours (UTC)")
		}
		if c.Go.LimitedRegions {
			notes = append(notes, "limited regions")
		}
		m.Note = strings.Join(notes, " · ")
		out = append(out, m)
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].In+out[i].Out < out[j].In+out[j].Out })
	return out, nil
}

// factorAt evaluates the catalog's multiplier conditions (UTC weekday and
// hour windows) for time t. Unknown conditions do not match.
func factorAt(peaks []json.RawMessage, t time.Time) float64 {
	f := 1.0
	for _, raw := range peaks {
		var m struct {
			When   map[string]json.RawMessage `json:"when"`
			Factor float64                    `json:"factor"`
		}
		if json.Unmarshal(raw, &m) == nil && m.Factor > 0 && cond(m.When, t) {
			f *= m.Factor
		}
	}
	return f
}

func cond(c map[string]json.RawMessage, t time.Time) bool {
	t = t.UTC()
	for k, v := range c {
		switch k {
		case "utc_days":
			var d struct {
				In []string `json:"in"`
			}
			json.Unmarshal(v, &d)
			day, ok := strings.ToLower(t.Weekday().String()[:3]), false
			for _, x := range d.In {
				ok = ok || x == day
			}
			if !ok {
				return false
			}
		case "utc_hours":
			var h struct{ Gte, Lt string }
			json.Unmarshal(v, &h)
			now := t.Format("15:04")
			if (h.Gte != "" && now < h.Gte) || (h.Lt != "" && now >= h.Lt) {
				return false
			}
		case "any", "all":
			var subs []map[string]json.RawMessage
			json.Unmarshal(v, &subs)
			hit := k == "all"
			for _, s := range subs {
				if k == "any" {
					hit = hit || cond(s, t)
				} else {
					hit = hit && cond(s, t)
				}
			}
			if !hit {
				return false
			}
		default:
			return false
		}
	}
	return true
}

// GoUsage is the plan allowance used so far, as percentages.
type GoUsage struct {
	Usage map[string]struct {
		Status   string    `json:"status"`
		Percent  float64   `json:"percent"`
		ResetsAt time.Time `json:"resetsAt"`
	} `json:"usage"`
}

func (o *OpenCode) usage() (*GoUsage, error) {
	req, _ := http.NewRequest("GET", opencodeBase+"/go/v1/usage", nil)
	req.Header.Set("Authorization", "Bearer "+o.key)
	req.Header.Set("User-Agent", "stt-bench-poc/1.0")
	resp, err := (&http.Client{Timeout: 10 * time.Second}).Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var u GoUsage
	if err := json.NewDecoder(resp.Body).Decode(&u); err != nil {
		return nil, err
	}
	return &u, nil
}

// ---- pricing ------------------------------------------------------------------

// ocUsage keeps cache reads and writes apart from fresh input: each vendor
// reports them differently and each is priced differently.
type ocUsage struct {
	Fresh, CacheRead, CacheWrite, Out int
}

func (u ocUsage) Prompt() int { return u.Fresh + u.CacheRead + u.CacheWrite }

func (m ocModel) cost(u ocUsage) float64 {
	in, out, cr, cw := m.In, m.Out, m.Cached, m.CWr
	if m.TierAt > 0 && u.Prompt() > m.TierAt {
		in, out, cr, cw = m.TierIn, m.TierOut, m.TierCached, m.TierCWr
	}
	if cw == 0 {
		cw = in
	}
	return (float64(u.Fresh)*in + float64(u.CacheRead)*cr + float64(u.CacheWrite)*cw + float64(u.Out)*out) / 1e6
}

// ---- client -------------------------------------------------------------------

type OpenCode struct {
	key, session string
	googleKey    string // GEMINI_API_KEY, for the Google-direct models
	hc           *http.Client
}

func newOpenCode(key string) *OpenCode {
	return &OpenCode{key: key, session: fmt.Sprintf("stt-bench-%d", time.Now().Unix()),
		hc: &http.Client{Timeout: 15 * time.Minute}}
}

func (o *OpenCode) post(url string, body any, out any) (int64, error) {
	b, _ := json.Marshal(body)
	req, _ := http.NewRequest("POST", url, bytes.NewReader(b))
	req.Header.Set("Content-Type", "application/json")
	if strings.HasPrefix(url, googleBase) {
		req.Header.Set("x-goog-api-key", o.googleKey)
	} else {
		req.Header.Set("Authorization", "Bearer "+o.key)
		req.Header.Set("User-Agent", "stt-bench-poc/1.0")
		req.Header.Set("x-opencode-session", o.session) // Go asks for a stable session id
	}
	if strings.HasSuffix(url, "/messages") {
		req.Header.Set("anthropic-version", "2023-06-01")
	}
	t0 := time.Now()
	resp, err := o.hc.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	rb, _ := io.ReadAll(resp.Body)
	ms := time.Since(t0).Milliseconds()
	short := strings.TrimPrefix(strings.TrimPrefix(url, opencodeBase), googleBase)
	if resp.StatusCode >= 300 {
		return ms, fmt.Errorf("opencode %s: %d %.300s", short, resp.StatusCode, strings.TrimSpace(string(rb)))
	}
	if err := json.Unmarshal(rb, out); err != nil {
		return ms, fmt.Errorf("opencode %s: bad JSON: %.200s", short, rb)
	}
	return ms, nil
}

// generate sends one user prompt and returns the text, normalised usage and
// latency. A reply cut off by the output cap comes back as an error.
func (o *OpenCode) generate(m ocModel, prompt string) (text string, u ocUsage, ms int64, err error) {
	switch m.Shape {
	case shapeChat:
		var r struct {
			Choices []struct {
				Message      struct{ Content string } `json:"message"`
				FinishReason string                   `json:"finish_reason"`
			} `json:"choices"`
			Usage struct {
				Prompt  int `json:"prompt_tokens"`
				Out     int `json:"completion_tokens"`
				Details struct {
					Cached int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
		}
		ms, err = o.post(m.BaseURL+"/chat/completions", map[string]any{
			"model": m.api(), "messages": []any{map[string]string{"role": "user", "content": prompt}},
		}, &r)
		if err != nil {
			return
		}
		u = ocUsage{Fresh: r.Usage.Prompt - r.Usage.Details.Cached, CacheRead: r.Usage.Details.Cached, Out: r.Usage.Out}
		if len(r.Choices) == 0 {
			return "", u, ms, fmt.Errorf("no choices")
		}
		if r.Choices[0].FinishReason == "length" {
			err = fmt.Errorf("output cut off at the length limit")
		}
		return r.Choices[0].Message.Content, u, ms, err

	case shapeResponses:
		var r struct {
			Output []struct {
				Type    string `json:"type"`
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
			} `json:"output"`
			Usage struct {
				In      int `json:"input_tokens"`
				Out     int `json:"output_tokens"`
				Details struct {
					Cached int `json:"cached_tokens"`
				} `json:"input_tokens_details"`
			} `json:"usage"`
			Incomplete *struct {
				Reason string `json:"reason"`
			} `json:"incomplete_details"`
		}
		ms, err = o.post(m.BaseURL+"/responses", map[string]any{"model": m.api(), "input": prompt}, &r)
		if err != nil {
			return
		}
		u = ocUsage{Fresh: r.Usage.In - r.Usage.Details.Cached, CacheRead: r.Usage.Details.Cached, Out: r.Usage.Out}
		var sb strings.Builder
		for _, it := range r.Output {
			if it.Type == "message" {
				for _, c := range it.Content {
					if c.Type == "output_text" {
						sb.WriteString(c.Text)
					}
				}
			}
		}
		if r.Incomplete != nil && r.Incomplete.Reason != "" {
			err = fmt.Errorf("incomplete: %s", r.Incomplete.Reason)
		}
		return sb.String(), u, ms, err

	case shapeMessages:
		var r struct {
			Content []struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content"`
			StopReason string `json:"stop_reason"`
			Usage      struct {
				In         int `json:"input_tokens"`
				Out        int `json:"output_tokens"`
				CacheRead  int `json:"cache_read_input_tokens"`
				CacheWrite int `json:"cache_creation_input_tokens"`
			} `json:"usage"`
		}
		ms, err = o.post(m.BaseURL+"/messages", map[string]any{
			"model": m.api(), "max_tokens": 32000,
			"messages": []any{map[string]string{"role": "user", "content": prompt}},
		}, &r)
		if err != nil {
			return
		}
		u = ocUsage{Fresh: r.Usage.In, CacheRead: r.Usage.CacheRead, CacheWrite: r.Usage.CacheWrite, Out: r.Usage.Out}
		var sb strings.Builder
		for _, c := range r.Content {
			if c.Type == "text" {
				sb.WriteString(c.Text)
			}
		}
		if r.StopReason == "max_tokens" {
			err = fmt.Errorf("output cut off at max_tokens (32000)")
		}
		return sb.String(), u, ms, err

	case shapeGemini:
		var r genResp
		var cached struct {
			Usage struct {
				Cached int `json:"cachedContentTokenCount"`
			} `json:"usageMetadata"`
		}
		var raw json.RawMessage
		ms, err = o.post(m.BaseURL+"/models/"+m.api()+":generateContent", map[string]any{
			"contents":         []any{map[string]any{"role": "user", "parts": []any{map[string]string{"text": prompt}}}},
			"generationConfig": map[string]any{"responseMimeType": "application/json"},
		}, &raw)
		if err != nil {
			return
		}
		json.Unmarshal(raw, &r)
		json.Unmarshal(raw, &cached)
		if r.Error != nil {
			return "", u, ms, fmt.Errorf("gemini %d: %s", r.Error.Code, r.Error.Message)
		}
		c := cached.Usage.Cached
		u = ocUsage{Fresh: r.Usage.Prompt - c, CacheRead: c, Out: r.Usage.Cand + r.Usage.Thought}
		if len(r.Candidates) == 0 || len(r.Candidates[0].Content.Parts) == 0 {
			return "", u, ms, fmt.Errorf("empty candidate")
		}
		var sb strings.Builder
		for _, p := range r.Candidates[0].Content.Parts {
			sb.WriteString(p.Text)
		}
		return sb.String(), u, ms, nil
	}
	return "", u, 0, fmt.Errorf("unknown API shape %q", m.Shape)
}

// ---- segmentation runs ----------------------------------------------------------

// llmSource is the transcript every segmentation model is fed: Soniox, the
// engine meant to replace Gemini for transcription.
const llmSource = "soniox"

// maxAttempts matches anubadok: a reply that is not valid JSON is retried.
const maxAttempts = 3

// LLMResult is one model's run of the segmentation prompt over one transcript.
type LLMResult struct {
	Model      string    `json:"model"`
	Label      string    `json:"label"`
	Vendor     string    `json:"vendor"`
	Source     string    `json:"source"` // engine whose transcript was used
	Status     string    `json:"status"` // pending | running | done | error
	Err        string    `json:"err,omitempty"`
	Fresh      int       `json:"fresh"`
	CacheRead  int       `json:"cache_read"`
	CacheWrite int       `json:"cache_write"`
	Out        int       `json:"out"`
	USD        float64   `json:"usd"`
	Factor     float64   `json:"factor,omitempty"`   // peak-hour multiplier already in USD
	Attempts   int       `json:"attempts,omitempty"` // calls made; failed ones are still paid for
	Ms         int64     `json:"ms"`
	Segments   []Segment `json:"segments"`
	Summary    string    `json:"summary"`
}

// segmentPrompt builds exactly the prompt Gemini.segment sends, so every
// model, Gemini direct included, is priced on the same input.
func segmentPrompt(entries []Entry, m ClassMeta, dur float64) string {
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
	return fmt.Sprintf(segPrompt, m.Title, m.Subject, m.Chapter, strings.Join(m.Topics, ", "), tj, dur, dur)
}

// parseJSONObject is parseLoose plus a fallback for models that put prose
// around the JSON: it retries on the outermost {...}.
func parseJSONObject(text string, v any) error {
	if err := parseLoose(text, v); err == nil {
		return nil
	}
	i, j := strings.Index(text, "{"), strings.LastIndex(text, "}")
	if i < 0 || j <= i {
		return fmt.Errorf("no JSON object in the reply")
	}
	return json.Unmarshal([]byte(text[i:j+1]), v)
}

func (a *App) runLLMs(id, source string, models []string) {
	r := a.st.get(id)
	e := r.Engines[source]
	prompt := segmentPrompt(e.Entries, r.Meta, r.Dur)
	sem := make(chan struct{}, 6)
	var wg sync.WaitGroup
	for _, mid := range models {
		m, _ := findModel(mid)
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			set := func(f func(*LLMResult)) {
				a.st.mutate(id, func(r *Run) {
					for _, x := range r.LLM {
						if x.Model == m.ID && x.Source == source {
							f(x)
						}
					}
				})
			}
			set(func(x *LLMResult) { x.Status = "running" })
			var out struct {
				Segments []gSeg `json:"segments"`
				Summary  string `json:"summary"`
			}
			var tot ocUsage
			var ms int64
			var usd, factor float64
			var err error
			attempts := 0
			// Retry only when the model answered but the JSON is broken; an
			// API error (auth, region, quota) will not fix itself.
			for attempts < maxAttempts {
				attempts++
				started := time.Now()
				text, u, cms, gerr := a.oc.generate(m, prompt)
				factor = factorAt(m.Peak, started)
				usd += m.cost(u) * factor
				ms += cms
				tot.Fresh, tot.CacheRead, tot.CacheWrite, tot.Out = tot.Fresh+u.Fresh, tot.CacheRead+u.CacheRead, tot.CacheWrite+u.CacheWrite, tot.Out+u.Out
				err = gerr
				if err != nil {
					break
				}
				if perr := parseJSONObject(text, &out); perr != nil {
					err = fmt.Errorf("unparseable reply after %d attempt(s): %v", attempts, perr)
					set(func(x *LLMResult) { x.Attempts = attempts })
					continue
				}
				break
			}
			u := tot
			set(func(x *LLMResult) {
				x.Fresh, x.CacheRead, x.CacheWrite, x.Out, x.Ms, x.Attempts = u.Fresh, u.CacheRead, u.CacheWrite, u.Out, ms, attempts
				x.USD, x.Factor = usd, factor
				if err != nil {
					x.Status, x.Err = "error", err.Error()
					return
				}
				x.Status, x.Summary = "done", out.Summary
				x.Segments = make([]Segment, len(out.Segments))
				for i, s := range out.Segments {
					x.Segments[i] = Segment{Topic: s.Topic, Start: clamp(s.Start, 0, r.Dur), End: clamp(s.End, 0, r.Dur), Text: s.Text}
				}
			})
		}()
	}
	wg.Wait()
}

func (a *App) createLLMRun(w http.ResponseWriter, req *http.Request) {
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
	source := llmSource
	e := r.Engines[source]
	if e == nil || len(e.Entries) == 0 {
		http.Error(w, "this run has no Soniox transcript", http.StatusBadRequest)
		return
	}
	var picked []string
	for _, mid := range req.Form["model"] {
		if _, ok := findModel(mid); ok {
			picked = append(picked, mid)
		}
	}
	if len(picked) == 0 {
		http.Redirect(w, req, "/runs/"+id, http.StatusSeeOther)
		return
	}
	a.st.mutate(id, func(r *Run) {
		// A rerun of a model on the same transcript replaces its old row.
		keep := r.LLM[:0]
		for _, x := range r.LLM {
			drop := false
			for _, p := range picked {
				drop = drop || (x.Model == p && x.Source == source)
			}
			if !drop {
				keep = append(keep, x)
			}
		}
		r.LLM = keep
		for _, mid := range picked {
			m, _ := findModel(mid)
			r.LLM = append(r.LLM, &LLMResult{Model: m.ID, Label: m.Label, Vendor: m.Vendor, Source: source, Status: "pending"})
		}
	})
	go a.runLLMs(id, source, picked)
	http.Redirect(w, req, "/runs/"+id+"#llm", http.StatusSeeOther)
}

// setupModels builds the model list: the OpenCode plan's catalog (Go loads
// it live, falling back to the fixed Zen list) plus Gemini models on
// Google's own API when GEMINI_API_KEY is set. Either key alone is enough.
func setupModels(a *App, ocKey, googleKey string) {
	if ocKey == "" && googleKey == "" {
		return
	}
	a.oc = newOpenCode(ocKey)
	a.oc.googleKey = googleKey
	var list []ocModel
	if ocKey != "" {
		a.plan = strings.ToLower(env("OPENCODE_PLAN", "go"))
		list = zenModels
		if a.plan != "go" {
			a.plan = "zen"
		} else if models, err := loadGoCatalog(ocKey); err != nil || len(models) == 0 {
			log.Printf("opencode: Go catalog unavailable (%v); falling back to the Zen list", err)
			a.plan = "zen"
		} else {
			list = models
			log.Printf("opencode: Go plan, %d models from the live catalog", len(models))
		}
	}
	if googleKey != "" {
		list = append(list, googleModels(time.Now())...)
	}
	ocModels = list
}
