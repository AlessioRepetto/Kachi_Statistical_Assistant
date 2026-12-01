<!-- Old DMAIC project mode (src/agent/dmaic_flow), disconnected from page 15 since step 3 of SPECIFICA_PROGETTO_DMAIC_AUTONOMO and to be deleted in step 5. Its guide section, moved here from USER_GUIDE.md on 1 December 2026: only that mode consults it, and the user guide describes the Statistical Assessment. -->

<!-- project-topic:dmaic_project -->

## DMAIC project mode: commands, stops and tables

This section describes the DMAIC project mode of the AI Assistant page (page 15). It is consulted by the assistant only in that mode.

### Commands

The buttons under the mode line change with the state:

- **Start DMAIC project** (conversational mode). On a new project it shows the question «What problem would you like to improve? You can also tell me what you already know.» and nothing is sent to the model. On a project kept in the session it shows where the project stands instead: a line «Back to {phase}: {reason}.» with the stage reached, the question still open when there is one, and, when the project is stopped, the reminder that only Resume lets it go on.
- **Sum up the project**: a summary written by the application from the project's records, without a calculation; available also while the project is stopped.
- **Stop DMAIC project**: nothing runs and nothing is proposed until **Resume DMAIC project**. Proposals and Yes/No questions waiting for a button are dropped. While stopped you can still write: new facts are recorded and questions on the project are answered.
- **Resume DMAIC project** (only while stopped): the stop is lifted, the path is checked again from the start and the line «Back to …» says what comes next. Nothing that was waiting is run again.
- **Leave DMAIC project**: the conversational mode answers from your next message; the project is kept. If no current review was shown, the application's summary is shown.
- **Delete DMAIC project** asks for a confirmation and removes the project only.

Each button carries the state it was drawn in: a click on a button drawn on an earlier state does nothing («This command is no longer current: nothing was done.»). **Clear conversation** keeps the project and drops only the buttons of the last answer. The **Yes** / **No** buttons answer only the question shown above them, one question at a time; another question of the application waits until an answer presents it. If the data that question was asked on change on another page before you answer (for example the file of the DOE page), its buttons are no longer offered and nothing is recorded for it. A Yes/No question on the file of the FMEA or DOE page whose buttons went with Stop, Leave or Clear, or with a message where you asked only to wait or for an explanation, without an answer, is asked again once in the stage of its branch; an answer already given is kept. A branch you declined (FMEA or DOE) is not proposed again until you choose it again.

The reason in «Back to …» comes from the project: after a stop, Resume; after a pause, what is missing to go on; after a partial exit of Analyze, its reason (prediction supported with the cause open, or hypotheses exhausted); «Analyze is complete» only when an actionable lever is supported within the verified scope; otherwise the next step. The notices of the commands are in the language known in the session, like the other texts of the application in the chat; without the provider only the translations already kept in the session are used. The button labels stay in English.

### Going to another page and coming back

In the same session the project is kept when you open another page and come back: the conversation, the stage, the open question, the results and the buttons still valid are where you left them. Coming back sends nothing to the model, runs nothing and asks nothing. If on another page you load or change the data (a new dataset, a table, the table of the FMEA page or the file of the DOE page), a button drawn on data that changed is no longer offered, the panel says so, and your next message checks again only what depends on the data that changed; the other buttons stay.

### The DMAIC project panel

The panel shows on separate lines the stage where the project stands with the reason recorded for it, the phase you declared (or none), what holds the path (stop, obstacle, pause, or none), the question still open, and the action available, then the problem, the measures, the baselines, the questions, the hypotheses and the results. It also says when the FMEA page holds a table not linked to the project, or the DOE page a file not yet available to the assistant, and when it will be proposed.

### FMEA table

The FMEA table is yours: write it in the **FMEA** tab of the **Structured data** panel (form or import) or on the FMEA page (page 12). The blank form the FMEA page creates is not a table filled in: at least one failure mode must be written. A table of the FMEA page filled in and not linked, or changed after it was linked, is shown in the panel at once and proposed with **Yes** / **No** when the project is at Analyze, hypotheses, where the FMEA is a choice, once for each version of the table; never in the other stages, during a stop, or in a message where you asked only to wait, to have an explanation or to see where the project stands. It is never linked by itself. When the scores of a linked table change, the priorities computed on the earlier scores go to review. If you correct the scores on the FMEA page after linking its table, the priorities built on the earlier scores are marked to review at once, whatever you answer to linking the new scores. This holds also when you go back to scores you had linked before: what counts is the table linked now and the link you made last, so the question on linking them is asked again, even for a change you had already made once before other links, and **Yes** links exactly the scores shown.

### DOE table

The data of an experiment carried out are a table apart from the analysis dataset, which does not change: one column per factor with its two real levels, one column with the response measured on each run, one row per run, a value in every cell. Load it in the **DOE** tab of the **Structured data** panel: the format is checked, a preview is shown, and the table can be removed from the list of the tables available to the assistant. The assistant receives only its reference, its number of rows and its column names, never a value.

A file uploaded on the DOE page (page 13, **Upload DOE file**) is kept in the session until you remove it there. In the project mode it is shown in the panel at once and proposed with **Yes** / **No** when the DOE branch is open in Analyze, verification (you chose the experiment, or you asked there for the analysis of an experiment), once for each version of the file (its name and its data: the same data uploaded under another name is another file, and the buttons of the question on the earlier name are no longer offered); not during a stop or a message where you asked only to wait or for an explanation. **Yes** makes it available to the assistant as a DOE table (with the same format check), **No** is remembered for that file. In both cases a DOE analysis runs only after you confirm, with **Yes** to a separate question of the application, that the table holds the data of the experiment really carried out with the factors and response named. A DOE file loaded from the **Data Upload** page replaces the analysis dataset instead: in the project mode it is treated as a new file and what was computed on the previous dataset goes to review.

### Limits

The project lives in the session only: reloading the page, closing the application or opening it in another browser tab starts again without the project. The return from another page keeps the project only in the same browser window.
