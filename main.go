package main

import (
	"bufio"
	"embed"
	"encoding/json"
	"fmt"
	"html/template"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

//go:embed web/*.html
var webFS embed.FS

type Config struct {
	SonioxKey, GeminiKey, OpenCodeKey         string
	SonioxModel                               string
	GeminiTranscribeModel, GeminiSegmentModel string
	SonioxUSDPerHour                          float64
	Addr                                      string
}

type App struct {
	cfg  Config
	st   *Store
	sx   *Soniox
	gm   *Gemini
	oc   *OpenCode
	plan string // go | zen
	tpl  *template.Template
}

// loadDotEnv reads KEY=VALUE lines from ./.env. Only this folder's file is
// read - never another project's.
func loadDotEnv(path string) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		k, v, ok := strings.Cut(line, "=")
		if ok && os.Getenv(strings.TrimSpace(k)) == "" {
			os.Setenv(strings.TrimSpace(k), strings.TrimSpace(v))
		}
	}
}

func env(k, d string) string {
	if v := strings.TrimSpace(os.Getenv(k)); v != "" {
		return v
	}
	return d
}

// ---- store ---------------------------------------------------------------

type Store struct {
	mu   sync.RWMutex
	dir  string
	runs map[string]*Run
}

func newStore(dir string) *Store {
	s := &Store{dir: dir, runs: map[string]*Run{}}
	os.MkdirAll(dir, 0o755)
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		b, err := os.ReadFile(filepath.Join(dir, e.Name(), "run.json"))
		if err != nil {
			continue
		}
		var r Run
		if json.Unmarshal(b, &r) == nil {
			if !r.Done { // server restarted mid-run
				r.Done, r.Err = true, "interrupted by a server restart"
			}
			for _, x := range r.LLM {
				if x.Status == "pending" || x.Status == "running" {
					x.Status, x.Err = "error", "interrupted by a server restart"
				}
			}
			for _, j := range r.Judges {
				if j.Status == "running" {
					j.Status, j.Err = "error", "interrupted by a server restart"
				}
			}
			s.runs[r.ID] = &r
		}
	}
	return s
}

func (s *Store) runDir(id string) string { return filepath.Join(s.dir, id) }

func (s *Store) get(id string) *Run {
	s.mu.RLock()
	defer s.mu.RUnlock()
	r := s.runs[id]
	if r == nil {
		return nil
	}
	b, _ := json.Marshal(r) // snapshot so callers never race the writers
	var c Run
	json.Unmarshal(b, &c)
	return &c
}

func (s *Store) put(r *Run) {
	s.mu.Lock()
	s.runs[r.ID] = r
	s.mu.Unlock()
	s.save(r)
}

func (s *Store) mutate(id string, f func(*Run)) {
	s.mu.Lock()
	r := s.runs[id]
	if r != nil {
		f(r)
	}
	s.mu.Unlock()
	if r != nil {
		s.mu.RLock()
		s.save(r)
		s.mu.RUnlock()
	}
}

func (s *Store) save(r *Run) {
	os.MkdirAll(s.runDir(r.ID), 0o755)
	b, _ := json.MarshalIndent(r, "", " ")
	os.WriteFile(filepath.Join(s.runDir(r.ID), "run.json"), b, 0o644)
}

func (s *Store) list() []*Run {
	s.mu.RLock()
	defer s.mu.RUnlock()
	var out []*Run
	for _, r := range s.runs {
		c := *r
		out = append(out, &c)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Created.After(out[j].Created) })
	return out
}

// ---- handlers --------------------------------------------------------------

func loadMeta() ClassMeta {
	var m ClassMeta
	if b, err := os.ReadFile("samples/class.json"); err == nil {
		json.Unmarshal(b, &m)
	}
	return m
}

func (a *App) render(w http.ResponseWriter, name string, data any) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if err := a.tpl.ExecuteTemplate(w, name, data); err != nil {
		log.Printf("render %s: %v", name, err)
	}
}

func (a *App) home(w http.ResponseWriter, r *http.Request) {
	meta := loadMeta()
	audioDur := probeDuration(filepath.Join("samples", meta.Audio))
	a.render(w, "home", map[string]any{
		"Meta": meta, "AudioMin": int(audioDur / 60), "Runs": a.st.list(),
		"HasSoniox": a.sx != nil, "HasGemini": a.gm != nil,
		"SonioxModel": a.cfg.SonioxModel, "GeminiModel": a.cfg.GeminiTranscribeModel,
	})
}

func (a *App) createRun(w http.ResponseWriter, r *http.Request) {
	r.ParseForm()
	meta := loadMeta()
	from, _ := strconv.ParseFloat(r.FormValue("from"), 64)
	length, _ := strconv.ParseFloat(r.FormValue("length"), 64)
	run := &Run{
		ID: time.Now().Format("20060102-150405"), Created: time.Now(), Meta: meta,
		ClipFrom: from * 60, Dur: length * 60, Diarize: r.FormValue("diarize") == "on",
		Stage: "queued", Engines: map[string]*Engine{
			"soniox": {Key: "soniox", Label: "Soniox", Sub: "Soniox transcript + Gemini segmentation",
				Enabled: r.FormValue("soniox") == "on", Status: "pending"},
			"gemini": {Key: "gemini", Label: "Gemini", Sub: "anubadok today: 55s chunks + Gemini segmentation",
				Enabled: r.FormValue("gemini") == "on", Status: "pending"},
		},
	}
	a.st.put(run)
	go a.execute(run.ID)
	http.Redirect(w, r, "/runs/"+run.ID, http.StatusSeeOther)
}

func (a *App) runPage(w http.ResponseWriter, r *http.Request) {
	run := a.st.get(r.PathValue("id"))
	if run == nil {
		http.NotFound(w, r)
		return
	}
	a.render(w, "run", a.view(run))
}

func (a *App) panel(w http.ResponseWriter, r *http.Request) {
	run := a.st.get(r.PathValue("id"))
	if run == nil {
		http.NotFound(w, r)
		return
	}
	a.render(w, "panel", a.view(run))
}

// view builds the page model for both the full page and the polled panel,
// so a refresh never loses the OpenCode settings.
func (a *App) view(run *Run) *View {
	v := buildView(run)
	v.HasOpenCode, v.Plan, v.JudgeDefault = a.oc != nil, a.plan, defaultJudge()
	v.HasOC, v.HasGoogle = a.oc != nil && a.oc.key != "", a.oc != nil && a.oc.googleKey != ""
	// The allowance is only worth a request when the form is on screen.
	if a.oc != nil && a.oc.key != "" && a.plan == "go" && !v.Running {
		if u, err := a.oc.usage(); err == nil {
			v.GoUsage = u
		}
	}
	return v
}

func (a *App) media(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if a.st.get(id) == nil {
		http.NotFound(w, r)
		return
	}
	http.ServeFile(w, r, filepath.Join(a.st.runDir(id), "clip.mp3"))
}

func main() {
	loadDotEnv(".env")
	cfg := Config{
		SonioxKey: env("SONIOX_API_KEY", ""), GeminiKey: env("GEMINI_API_KEY", ""), OpenCodeKey: env("OPENCODE_API_KEY", ""),
		SonioxModel:           env("SONIOX_MODEL", "stt-async-v6"),
		GeminiTranscribeModel: env("GEMINI_TRANSCRIBE_MODEL", "gemini-3.1-pro-preview"),
		GeminiSegmentModel:    env("GEMINI_SEGMENT_MODEL", "gemini-3.1-pro-preview"),
		SonioxUSDPerHour:      0.10, Addr: env("ADDR", "127.0.0.1:8088"),
	}
	a := &App{cfg: cfg, st: newStore("runs")}
	if cfg.SonioxKey != "" {
		a.sx = newSoniox(cfg.SonioxKey, cfg.SonioxModel)
	}
	if cfg.GeminiKey != "" {
		a.gm = newGemini(cfg.GeminiKey)
	}
	setupModels(a, cfg.OpenCodeKey, cfg.GeminiKey)
	a.tpl = template.Must(template.New("").Funcs(funcs).ParseFS(webFS, "web/*.html"))

	mux := http.NewServeMux()
	mux.HandleFunc("GET /{$}", a.home)
	mux.HandleFunc("POST /runs", a.createRun)
	mux.HandleFunc("GET /runs/{id}", a.runPage)
	mux.HandleFunc("GET /runs/{id}/panel", a.panel)
	mux.HandleFunc("GET /media/{id}", a.media)
	mux.HandleFunc("POST /runs/{id}/llm", a.createLLMRun)
	mux.HandleFunc("POST /runs/{id}/judge", a.createJudge)

	fmt.Printf("soniox-poc on http://%s  (soniox key: %v, gemini key: %v, opencode key: %v)\n", cfg.Addr, a.sx != nil, a.gm != nil, a.oc != nil)
	log.Fatal(http.ListenAndServe(cfg.Addr, mux))
}
