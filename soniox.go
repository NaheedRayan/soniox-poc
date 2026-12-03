package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"
)

const sonioxBase = "https://api.soniox.com/v1"

type Soniox struct {
	key   string
	model string
	hc    *http.Client
}

type sxToken struct {
	Text       string  `json:"text"`
	StartMs    int     `json:"start_ms"`
	EndMs      int     `json:"end_ms"`
	Confidence float64 `json:"confidence"`
	Speaker    string  `json:"speaker"`
}

func newSoniox(key, model string) *Soniox {
	return &Soniox{key: key, model: model, hc: &http.Client{Timeout: 10 * time.Minute}}
}

func (s *Soniox) do(method, path string, body io.Reader, ctype string, out any) error {
	req, err := http.NewRequest(method, sonioxBase+path, body)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+s.key)
	if ctype != "" {
		req.Header.Set("Content-Type", ctype)
	}
	resp, err := s.hc.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode >= 300 {
		return fmt.Errorf("soniox %s %s: %d %s", method, path, resp.StatusCode, strings.TrimSpace(string(b)))
	}
	if out != nil {
		return json.Unmarshal(b, out)
	}
	return nil
}

func (s *Soniox) upload(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	fw, err := mw.CreateFormFile("file", filepath.Base(path))
	if err != nil {
		return "", err
	}
	if _, err = io.Copy(fw, f); err != nil {
		return "", err
	}
	mw.Close()
	var out struct {
		ID string `json:"id"`
	}
	if err := s.do("POST", "/files", &buf, mw.FormDataContentType(), &out); err != nil {
		return "", err
	}
	return out.ID, nil
}

type sxResult struct {
	Tokens       []sxToken
	AudioMs      int
	UploadMs     int64
	ProcessMs    int64
	TranscriptID string
}

// Transcribe uploads the file, runs an async job, polls it to completion and
// returns the tokens. stage is called with a short human status line.
func (s *Soniox) Transcribe(path, context string, diarize bool, stage func(string)) (*sxResult, error) {
	res := &sxResult{}
	stage("uploading audio to Soniox")
	t0 := time.Now()
	fileID, err := s.upload(path)
	if err != nil {
		return nil, err
	}
	res.UploadMs = time.Since(t0).Milliseconds()

	// context is sent as a plain string: the docs allow "object | string" and
	// the string form needs no schema we have not verified.
	req := map[string]any{
		"model":                      s.model,
		"file_id":                    fileID,
		"language_hints":             []string{"bn"},
		"enable_speaker_diarization": diarize,
		"context":                    context,
	}
	b, _ := json.Marshal(req)
	var created struct {
		ID string `json:"id"`
	}
	stage("queued at Soniox")
	t1 := time.Now()
	if err := s.do("POST", "/transcriptions", bytes.NewReader(b), "application/json", &created); err != nil {
		return nil, err
	}
	res.TranscriptID = created.ID
	defer func() {
		// Best effort: Soniox keeps data 30 days otherwise. The file-delete
		// path is not in the docs we could read, so a failure here is logged only.
		if err := s.do("DELETE", "/transcriptions/"+created.ID, nil, "", nil); err != nil {
			log.Printf("soniox cleanup (transcription): %v", err)
		}
		if err := s.do("DELETE", "/files/"+fileID, nil, "", nil); err != nil {
			log.Printf("soniox cleanup (file): %v", err)
		}
	}()

	for {
		var st struct {
			Status       string `json:"status"`
			AudioMs      int    `json:"audio_duration_ms"`
			ErrorMessage string `json:"error_message"`
		}
		if err := s.do("GET", "/transcriptions/"+created.ID, nil, "", &st); err != nil {
			return nil, err
		}
		switch st.Status {
		case "completed":
			res.ProcessMs = time.Since(t1).Milliseconds()
			res.AudioMs = st.AudioMs
			var tr struct {
				Tokens []sxToken `json:"tokens"`
			}
			if err := s.do("GET", "/transcriptions/"+created.ID+"/transcript", nil, "", &tr); err != nil {
				return nil, err
			}
			res.Tokens = tr.Tokens
			return res, nil
		case "error":
			return nil, fmt.Errorf("soniox job failed: %s", st.ErrorMessage)
		default:
			stage("transcribing (" + st.Status + ")")
			time.Sleep(2 * time.Second)
		}
	}
}

// tokensToEntries turns Soniox's sub-word tokens into transcript lines shaped
// like anubadok's entries: split at sentence punctuation, speaker changes,
// pauses over 1.2s and lines longer than 25s.
func tokensToEntries(toks []sxToken) []Entry {
	var out []Entry
	var cur strings.Builder
	var start, end float64
	var speaker string
	have := false

	flush := func() {
		t := strings.TrimSpace(cur.String())
		if t != "" {
			out = append(out, Entry{Text: t, Start: round2(start), End: round2(end), Speaker: speaker})
		}
		cur.Reset()
		have = false
	}
	for _, tk := range toks {
		s, e := float64(tk.StartMs)/1000, float64(tk.EndMs)/1000
		if have && (tk.Speaker != speaker || s-end > 1.2 || e-start > 25) {
			flush()
		}
		if !have {
			start, speaker, have = s, tk.Speaker, true
		}
		cur.WriteString(tk.Text)
		end = e
		tt := strings.TrimSpace(tk.Text)
		if r, _ := utf8.DecodeLastRuneInString(tt); r == '।' || r == '.' || r == '?' || r == '!' {
			flush()
		}
	}
	flush()
	return out
}

func round2(f float64) float64 { return float64(int(f*100+0.5)) / 100 }
