package httpapi

import (
	"encoding/json"
	"math"
	"slices"
	"strings"
	"unicode"
)

const maxTrainingDigestBytes = 8192

// trainingDigest is the singlomers.agent_training.v1 view of a training job: at most 8,192 bytes for an agent.
// It is build_training_agent_digest() of agent_format.py.
func trainingDigest(job map[string]any) map[string]any {
	progress, _ := job["progress"].(map[string]any)
	metrics, _ := job["metrics"].(map[string]any)
	hyper, _ := job["hyperparams"].(map[string]any)
	history, _ := metrics["history"].([]any)
	if len(history) == 0 {
		history, _ = progress["history"].([]any)
	}
	eval := map[string]any{}
	if als, ok := metrics["als_eval"].(map[string]any); ok && len(als) > 0 {
		reconstruction, _ := als["reconstruction"].(map[string]any)
		overall, _ := reconstruction["overall"].(map[string]any)
		trained, ok1 := overall["trained_spearman"].(float64)
		base, ok2 := overall["base_spearman"].(float64)
		if ok1 && ok2 {
			eval["als_spearman_delta"] = math.Round((trained-base)*1e4) / 1e4
		}
		eval["als_eval"] = als
	} else if accuracy, ok := metrics["accuracy"]; ok {
		eval = map[string]any{"accuracy": accuracy, "macro_f1": metrics["macro_f1"], "classes": metrics["classes"]}
	}
	summary := map[string]any{
		"epoch": progress["epoch"], "epochs": progress["epochs"], "val_spearman": progress["val_spearman"],
		"val_loss": progress["val_loss"], "milestones": milestones(history),
	}
	digest := map[string]any{
		"schema": "singlomers.agent_training.v1",
		"id":     job["id"], "name": label(job["name"], 120), "recipe": job["recipe"], "base_model": job["base_model"],
		"state": job["state"], "classifier_id": job["classifier_id"], "deployed_model": job["deployed_model"],
		"preemptions": job["preemptions"], "recoveries": job["recoveries"],
		"gpu_budget":       map[string]any{"max_gpu_seconds": hyper["max_gpu_seconds"]},
		"progress_summary": summary, "eval_summary": eval, "error": nil,
	}
	if text := label(job["error"], 500); text != "" {
		digest["error"] = text
	}
	// 3 fixed cuts. After the last one, each field that stays has a known size.
	for _, cut := range []func(){
		func() { delete(eval, "als_eval") },
		func() { summary["milestones"] = []any{} },
		func() { delete(eval, "classes") },
	} {
		if raw, err := json.Marshal(digest); err == nil && len(raw) <= maxTrainingDigestBytes {
			break
		}
		cut()
		digest["truncated"] = true
	}
	return digest
}

// milestones keeps at most 12 points of the history: 5 at the quarters, and the first preemptions.
func milestones(history []any) []any {
	n := len(history)
	if n <= 12 {
		return append([]any{}, history...)
	}
	keep := []int{0, n / 4, n / 2, 3 * n / 4, n - 1}
	for i, point := range history {
		entry, _ := point.(map[string]any)
		if preempted, _ := entry["preempted"].(bool); preempted && len(keep) < 12 && !slices.Contains(keep, i) {
			keep = append(keep, i)
		}
	}
	slices.Sort(keep)
	out := make([]any, 0, len(keep))
	for _, i := range keep {
		out = append(out, history[i])
	}
	return out
}

// label makes 1 short line of a text that a user or a job wrote.
func label(value any, limit int) string {
	text, _ := value.(string)
	text = strings.TrimSpace(strings.Map(func(r rune) rune {
		if unicode.IsControl(r) {
			return ' '
		}
		return r
	}, text))
	if runes := []rune(text); len(runes) > limit {
		return string(runes[:limit])
	}
	return text
}
