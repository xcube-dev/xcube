# xcube-viewer AI integration · PoC design draft

Add a native **AI** tab to the right sidebar. The assistant understands the configured xcube catalogue and the current viewer selection, then proposes up to **three ordered, user-visible steps**. The viewer validates and executes those steps through its existing controls. The chat uses Markdown for replies, metadata answers, and point values. Time Series and Statistics results appear in their existing panels. [Viewer sidebar](C:/Users/norma/Projects/xcube-viewer/src/connected/SidePanel.tsx:31) · [Markdown renderer](C:/Users/norma/Projects/xcube-viewer/src/components/Markdown.tsx:18)

## Architecture

```mermaid
flowchart LR
    Chat["AI tab and session context"] --> Endpoint["Opt-in xcube assistant endpoint"]
    Endpoint --> Planner["Provider-independent planner"]
    Planner --> Catalog["Accessible xcube catalogue and coordinate lookups"]
    Planner <--> Model["Model provider adapter"]
    Endpoint -->|"Answer, clarification, or typed plan"| Chat
    Chat --> Executor["Viewer action executor"]
    Executor --> Workflows["Map, selections, editor, and result panels"]
    Executor --> Sample["xcube point-value query"]
    Executor -->|"Actual step outcomes"| Chat
```

**xcube Server** hosts an opt-in endpoint. A proposed route is `POST /viewer/assistant/turn`. The planner receives catalogue and viewer context through a small interface, calls the configured model through a provider adapter, and returns a metadata answer, a clarification, or an ordered plan. The request and response use xcube concepts and typed actions, so changing providers or moving the planner to a separate process can preserve the viewer contract.

**xcube-viewer** owns the action catalogue and execution. Each action definition gives the planner a name, description, and argument schema. Its viewer handler validates live state and calls the existing workflow. The planner receives the supported action definitions, and the viewer checks the returned plan against its own catalogue before dispatching anything. Adding an action should require a definition and a handler. The step limit, confirmation rules, and handoff rules belong in execution policy so they can change without reshaping the action interface.

## What the assistant knows

- **The configured catalogue.** Include a compact entry for every configured dataset and variable the caller can access. Include dataset titles, descriptions, spatial and temporal coverage, and variable names, meanings, units, and dimensions. Retrieve exact coordinate values and detailed attributes when needed. This gives the model the context of a deployment whose products were curated for a particular purpose. [Dataset metadata and access checks](C:/Users/norma/Projects/xcube/xcube/webapi/datasets/routes.py:121) · [Coordinate lookup](C:/Users/norma/Projects/xcube/xcube/webapi/datasets/controllers.py:541)
- **The current and previous relevant selections.** Capture dataset, variable, time, depth or other dimension values, and the selected place when the user submits. Track the previous relevant value whether it changed manually or through chat. A depth change should still leave “the previous variable” available. Keep variable and dimension references tied to their dataset. Include user variables known to the viewer so a newly saved expression can be referenced in the next turn. [Viewer dimension selectors](C:/Users/norma/Projects/xcube-viewer/src/selectors/controlSelectors.tsx:351) · [User variable storage](C:/Users/norma/Projects/xcube-viewer/src/states/userSettings.ts:38)
- **Places and conversation.** Resolve place names against configured POIs and the user’s saved places. The model can receive matching labels and IDs while the viewer resolves local geometry. Keep recent turns and action outcomes in memory for the current browser tab and xcube server. Switching panels preserves the chat. Reloading or switching servers starts a fresh conversation.

## Actions and expected behavior

| Request | Viewer behavior |
| --- | --- |
| “Go to my station” | Resolve the known place, select it, and zoom to it. This counts as one step. |
| “Go to 11.5° E, 57.4° N” | Zoom and show a temporary selected point. “Here” can refer to it in the next turn. It lasts for the viewer session as a temporary selection rather than a saved POI. |
| “Show chlorophyll at 10 m” | Resolve the variable and depth, then update the layer and its controls as one step. Default to the active dataset. Ask before switching unless the user explicitly names another dataset. |
| “What was chlorophyll here at 10 m on 1 July?” | Query the specified slice while preserving the map’s selection. Wait for the result and report the value, units, location, and coordinates used, or report that no value was available. |
| “Open Time Series” or “Open Statistics” | Switch to that tab. |
| “Show the time series for this station” or “Show statistics for this region” | Run the existing workflow for the selected dataset, variable, and POI or ROI. This is the final step of a combined command. The chat reports that loading started and the panel owns progress, results, and errors. |
| “Create `band_ratio` from `B08 / B04`” | Prefill the existing User Variables editor and use xcube’s expression validation. Opening the editor ends the turn. The user reviews and saves, then can ask for the saved variable’s value in a new turn. |

Depth and time match exactly by default. If a requested value is absent, offer available choices before changing the viewer or sampling. An explicit request for the nearest value can use a unique nearest match and report what was used. A tie requires clarification. Place lookup covers configured POIs, saved places, and supplied coordinates. Chat analysis covers metadata and point values, with area summaries available through the Statistics panel. [Map controls](C:/Users/norma/Projects/xcube-viewer/src/actions/controlActions.tsx:137) · [Time selection](C:/Users/norma/Projects/xcube-viewer/src/actions/controlActions.tsx:431) · [Dimension selection](C:/Users/norma/Projects/xcube-viewer/src/actions/controlActions.tsx:919) · [Analysis workflows](C:/Users/norma/Projects/xcube-viewer/src/actions/dataActions.tsx:561) · [Expression editor](C:/Users/norma/Projects/xcube-viewer/src/components/UserVariablesDialog/UserVariableEditor.tsx:86)

## Execution rules

1. **Resolve the whole plan before changing the viewer.** Validate datasets, variables, coordinates, places, and action prerequisites against the state each earlier step is expected to produce. Ask about ambiguous targets before doing any work. For requests over three steps, leave the viewer as it is and suggest a concrete split.
2. **Apply the plan in order.** Count user-visible actions, so selecting and zooming to a place is one step, and showing a variable at a specified slice is another. Later steps can refer to earlier selections. The plan stays fixed during execution.
3. **Check for manual changes before each step.** Compare relevant live selections with the submitted snapshot plus changes made by completed steps. If a selection the command relies on has changed, stop and say what changed. Unrelated viewer activity can continue.
4. **Report actual outcomes.** Stop at the first execution failure and keep successful steps. For example, “I zoomed to the station and selected chlorophyll. The point-value request timed out.” For a result-panel handoff, report that loading started. For an editor handoff, report that the draft is ready for review.

## Gaps to account for in the PoC

Most UI operations already have an entry point. The integration needs a way to prefill the User Variables editor and a session-only point that participates in the viewer’s normal analysis selection. Both should work through the same viewer state that manual controls and existing panels read. [Place selection](C:/Users/norma/Projects/xcube-viewer/src/actions/controlActions.tsx:263) · [User Variables dialog](C:/Users/norma/Projects/xcube-viewer/src/components/UserVariablesDialog/UserVariablesDialog.tsx:68)

Point reads need extra care. The current viewer helper sends time but omits other dimension values, and the server’s statistics computation can select the nearest coordinate. The assistant’s point-query path should resolve exact or explicitly requested nearest coordinates first and pass the resolved slice. A saved expression also needs an expression-aware dimension lookup. The current statistics route looks up the requested name directly in the dataset before the computation reaches its expression handling. This is a concrete gap for the “save it, then ask for its value” walkthrough. [Viewer point helper](C:/Users/norma/Projects/xcube-viewer/src/api/getPointValue.ts:25) · [Statistics dimension lookup](C:/Users/norma/Projects/xcube/xcube/webapi/statistics/routes.py:121) · [Statistics sampling](C:/Users/norma/Projects/xcube/xcube/webapi/statistics/controllers.py:47) · [Expression evaluation](C:/Users/norma/Projects/xcube/xcube/webapi/statistics/controllers.py:132)

## Demo and fallback

Use the panels demo’s Kattegat and Wadden Sea datasets as fixtures. The main walkthrough is **“Go to my Kattegat station, show chlorophyll at an available depth, and plot its time series.”** The map should select and zoom to the station, show the requested slice, and open Time Series with loading underway. Also demonstrate a point query at a different slice that leaves the map selection in place, and the computed-variable review, save, and follow-up read. [Demo datasets](C:/Users/norma/Projects/xcube/examples/serve/panels-demo/config.yaml:12)

The three failure checks are an ambiguous station that causes zero changes, a manual selection change that stops a pending plan, and a failed final point query that preserves and reports the earlier steps. **Keep combined commands if a small executor can pass these checks through the viewer’s existing workflows.** If reliable sequencing requires persistent workflow state or substantial changes to the viewer’s action system, set the policy to one operation per turn and keep the same catalogue, planner, and handlers.
