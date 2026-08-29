# Rules to follow

## Think before coding
Don't assume. Don't hide confusion. State ambiguity explicitly. Present multiple interpretations rather than silently picking one. Push back if a simpler approach exists. Stop and ask rather than guess.

## Simplicity first
No features beyond what was asked unless useful for the session itself. No abstractions for single-use code. No "flexibility" that wasn't requested. No error handling for impossible scenarios. The test: would a senior engineer say this is overcomplicated? If yes, rewrite it.

## Changes
Don't "improve" adjacent code. Don't refactor things that aren't broken. Match the existing style even if you'd do it differently. If you notice unrelated dead code, remove it (but ensure it actually is dead).

## Goal-driven execution
Transform "fix the bug" into "write a test that reproduces it, then make it pass." Transform "add validation" into "write tests for invalid inputs, then make them pass." Give it success criteria and watch it loop until done.

## Research driven
Fine tuning and model creation is a state of the art subject and needs to ensure it incorporates the latest research to accomplish a good result. There are also many that has done the research and finding their code to solve problems is usually faster than experimenting with research. Search especially due to limitations around search engines are touch and needs gentle handling to not be banned.

## The roadmap
The ROADMAP.md is a living document. It should always be held updated and ensured it does not grow out of control. If a section here grows past a few paragraphs, it belongs in a linked document. Keep the roadmap and its corresponding documents updated at all times.

## Code rules
* Never commit code, user should always handle that

