"""DMAIC project mode: project state, blocking rules, admission, and the loop the user starts with a command.

`state` holds the records, `manifest` the 40 capabilities with their limits, `admission` decides what can run,
`commit` is the only writer of the state and `review` selects what a change sends to review: no model there. `loop` is
the LangGraph turn with its budget, `prompts` what the model receives, `answer` and `notes` the checks and fixed texts of
the answer, `panel` what the project shows, `mode` entering, leaving and the functions the page and the benches call.
"""
