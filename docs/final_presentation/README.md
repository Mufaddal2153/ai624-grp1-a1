# Final presentation (2026-12-20)

**Long Context Tool-Calling Agent on Raspberry Pi 5** — AI624, LUMS, Project A1, Group 1.

- `final_presentation.pdf`: all 46 slides, one per page (1920×1080 renders).
- `source/`: the deck as authored. `deck.json` gives the slide order, `deck.css` the shared styles,
  and `slides/<id>.html` holds one slide each, with its speaker notes in the `<aside>` element.

## Slide order

| Slides | Content |
|---|---|
| 1–5 | Title, task and split, the four problems, baseline, map of every step |
| 6–10 | Model and runtime steps (kept, discarded); harness steps (kept, discarded) |
| 11–14 | Wall time and accuracy per step, Pareto plot, results, final stack and live demo |
| 15 | Questions |
| 16–25 | Appendix A1–A9: summary tables for every step, benchmarks, expected questions |
| 26–44 | Appendix A10: one slide per step, S1 to H10, in run order |
| 45–46 | Lessons and close |

All numbers come from `results/lineage.md`, `results/harness_improvements.md` and
`results/plots/pareto_points.csv`. The "Open live demo" button on slide 14 points at the local
dashboard (`dashboard/start_live.cmd`, http://127.0.0.1:8770).
