package main

import "time"

type ClassMeta struct {
	ID      string   `json:"id"`
	Title   string   `json:"title"`
	Subject string   `json:"subject"`
	Klass   string   `json:"klass"`
	Chapter string   `json:"chapter"`
	Topics  []string `json:"topics"`
	Audio   string   `json:"audio"`
}

type Entry struct {
	Text    string  `json:"text"`
	Start   float64 `json:"start"`
	End     float64 `json:"end"`
	Speaker string  `json:"speaker,omitempty"`
}

type Segment struct {
	Topic string  `json:"topic"`
	Text  string  `json:"text"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

// Call is one paid request, kept so waste (failed attempts) stays visible.
type Call struct {
	Kind    string  `json:"kind"` // chunk | segmentation
	Model   string  `json:"model"`
	Idx     int     `json:"idx"`
	Attempt int     `json:"attempt"`
	Status  string  `json:"status"`
	Prompt  int     `json:"prompt"`
	Audio   int     `json:"audio"`
	Out     int     `json:"out"`
	USD     float64 `json:"usd"`
	Ms      int64   `json:"ms"`
	Err     string  `json:"err,omitempty"`
}

type Engine struct {
	Key      string `json:"key"`
	Label    string `json:"label"`
	Sub      string `json:"sub"`
	Enabled  bool   `json:"enabled"`
	Status   string `json:"status"` // pending | running | done | error
	Stage    string `json:"stage"`
	Progress int    `json:"progress"`
	Err      string `json:"err,omitempty"`

	Entries  []Entry   `json:"entries"`
	Segments []Segment `json:"segments"`
	Summary  string    `json:"summary"`
	Calls    []Call    `json:"calls"`

	TranscribeMs int64 `json:"transcribe_ms"`
	SegmentMs    int64 `json:"segment_ms"`

	// Transcription spend in USD. For Soniox this is audio-hours x price; for
	// Gemini it is the sum of every chunk call, failed attempts included.
	TranscribeUSD float64 `json:"transcribe_usd"`
	SegmentUSD    float64 `json:"segment_usd"`
	Model         string  `json:"model"`
}

type Run struct {
	ID       string             `json:"id"`
	Created  time.Time          `json:"created"`
	Meta     ClassMeta          `json:"meta"`
	ClipFrom float64            `json:"clip_from"`
	Dur      float64            `json:"dur"`
	Diarize  bool               `json:"diarize"`
	Stage    string             `json:"stage"`
	Done     bool               `json:"done"`
	Err      string             `json:"err,omitempty"`
	Engines  map[string]*Engine `json:"engines"`
	Media    string             `json:"media"`
	LLM      []*LLMResult       `json:"llm,omitempty"`    // OpenCode segmentation comparison
	Judges   []*JudgeRun        `json:"judges,omitempty"` // blind LLM grading of those outputs
}
