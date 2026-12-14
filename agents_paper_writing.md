# Writing Manuscripts and Responding to Referees

Use **Part I** for all manuscript work. For a referee report, also follow **Part II** for the manuscript revisions and the point-by-point reply. Follow the user's scope, the journal's requirements, and the project's instructions. Verify scientific choices, file locations, and the review baseline in the current project.

For N-sigma work only, consult the [project instructions](project2/07_Nsgm/AGENTS.md) and verify them against current sources.

## Part I. Writing and Revising Manuscripts

### Prose and Argument

- Read the relevant source material before stating another work's result or interpretation. Do not infer conclusions from titles, abstracts, or a later paper's summary when the original discussion is available.
- Organize a paragraph around one point. State its purpose early, make the reasoning explicit, and connect it naturally to the preceding and following paragraphs.
- Put each explanation in the section where its method or result belongs. Introduce a method before interpreting results that depend on it.
- Define specialized terms and abbreviations before relying on them. Distinguish concepts or methods with similar names when their data, assumptions, or interpretation differ.
- Make comparisons quantitative enough to establish the claimed scale of an effect, but do not catalogue values whose comparison is already clear from a figure.
- When substantive rewriting is authorized, integrate revisions into the affected argument rather than appending isolated sentences. Propagate consequential changes to equations, notation, figures, captions, and conclusions.
- Remove repetition, empty roadmap language, unsupported qualifications, and defensive claims. Keep caveats that are necessary for scientific accuracy.
- Treat editorial questions as requests for judgment. Check the original wording and explain why a change is needed or why the original should stand. If the user asks only for an explanation, a review, or a proposed formulation, leave the files unchanged.
- Prefer direct, precise wording. Avoid rhetorical questions and semicolons in prose unless there is a clear technical or grammatical need.
- Use the conventions of the target journal and relevant field papers as style references, not as substitutes for checking the science.
- Do not make manuscript-wide punctuation or typographic normalizations during a focused revision. Preserve the source style and review history unless the user explicitly requests a separate copy-editing pass; fix the requested figure labels independently.
- Explain the operational meaning of a construction before using it: distinguish the formal definition from how its parameters are determined and how the resulting observable is analyzed.
- Connect observations to decisions in a natural sequence: identify the comparison, describe the relevant behavior, explain its physical meaning, and state the resulting analysis choice. Prefer explicit causal connections over compressed lists of outcomes.
- Discuss literature comparisons as scientific analyses, not as plot rows. Identify the cited work and its method, then explain the physical reason for the comparison; use marker descriptions only to help locate the corresponding results.
- Match the organization of related comparison figures to the scientific discussion. In an integrated discussion, introduce both figures together, distinguish their roles, and explain each work's adopted result alongside its alternative methods. A separate discussion may instead introduce them sequentially. Follow the agreed structure, cite the appropriate figure for each claim, and avoid repeating the selection discussion.
- When a concluding summary is useful, synthesize the setup, main findings, and physical implications before the outlook. Include only numerical anchors that serve this synthesis, and avoid repeating the same results in both a summary paragraph and a list.

### Collaborative Revision

- Distinguish agreement to implement wording from approval to remove its review markings. Keep edits covered by the agreed markup convention marked until the user accepts them into the review baseline.
- Compare the current working manuscript against the latest explicitly approved snapshot, not an accumulating older draft. Keep that snapshot frozen until approval. When pure figure moves are normalized to avoid duplicate floats in a review, disclose the normalization and show the revised placement; preserve the original artwork for figures whose contents changed.
- Treat senior coauthors' revisions as style references. Read their changes in context and learn reusable patterns of explanation, paragraph organization, and scientific emphasis rather than automatically replacing their wording with the assistant's preferred phrasing.
- Compare the structure before and after an edit, not just individual sentences. Notice how definitions are placed before result comparisons, fit cases are explained through their explicit assumptions, and supporting algebra is shortened when it is not needed for the physical conclusion.
- After moving or splitting discussion, recheck every contextual explanation, comparison, and figure reference in its new location. Keep convention conversions attached to the results they concern, rather than carrying over an introduction that no longer matches the figure.
- When simplifying a technical explanation, retain the physical mechanism and the limits of the evidence. Prefer already defined quantities and standard terminology over new shorthand or extra notation. More equations are not automatically a clearer explanation.
- Keep coauthor comments and replies brief and focused on the remaining question or requested action. Correct an understood problem directly rather than adding a redundant reply. Preserve unresolved comments and ask the relevant coauthor to review the revised passage without repeating its detailed edit history.
- Preserve coauthor language and organization unless the user explicitly requests rewriting. During a correctness check, distinguish factual errors, inconsistent notation, broken references, and obvious typos from optional stylistic preferences. Make only the smallest authorized corrections. Do not add unsolicited caveats, shared-data notes, or explanations of routine plotting conventions during a correction pass. Do not turn internal discussion or the history of our decisions into manuscript justifications. State necessary analysis choices briefly, without repeating them in captions and discussion.
- When adding an explanation, keep the surrounding original wording verbatim. Before rebuilding, review every deletion and substitution in the source diff and keep only those required by the requested change.
- Editorial authority does not replace scientific verification. Learn from the writing without adopting an accidental typo or an unsupported claim as a general rule, and flag substantive concerns separately.
- Record transferable lessons in this general guide, not project-specific results, numerical choices, or a history of individual edits. Reconcile new guidance with existing rules instead of adding contradictory instructions.

### Figures and Tables

- For result and method comparison plots, describe fit ranges in the corresponding discussion text, not in captions. Use the defined fit-bound symbol with an approximate physical value, such as `$t_s^{\rm low}\approx 1$ fm` or `$t_s^{\rm low}\approx 0.5$ fm`, without redundant decimals or detailed lattice-unit bounds, fit-window pairs, or insertion cuts. Keep precise technical definitions in the analysis section where needed. Keep captions focused on the displayed results, symbols, and methods. Do not explain statistical/systematic error conventions in plot captions unless the user explicitly requests it.
- Cite figures directly with their labels in the text, rather than calling them the first or second figure. When quoting literature results, preserve the published error components without routinely spelling out statistical/systematic labels; briefly explain an unusual final-value prescription when needed.
- For literature comparisons, use the authors' quoted result in the required convention. If separate statistical/systematic components are not explicitly identified for that result, show one quoted error bar rather than infer a decomposition from another table or convention.
- Explain shared visual conventions at their first appearance. Later captions can refer back and describe only what changes.
- Identify the plotted quantity and explain panels in reading order. Define meaningful symbols, colors, lines, and bands, but do not narrate obvious visual facts.
- Keep captions for related figures consistent in terminology, notation, and explanation order. Check captions against the rendered figure and the analysis it represents.
- Distinguish the displayed subset from the data used in fits. Recheck statements such as "all separations are shown" after thinning a plot, and do not let a channel-specific display convention become an incorrect blanket statement for other channels.
- Table captions should identify the quantities and define non-obvious headers or symbols.
- Discuss a figure near its first substantive use. Keep figure and table numbering in order of first discussion, and inspect the compiled document because float placement can differ from source order.
- For comparison figures, establish inclusion criteria and ordering before adding studies. Apply them equally to old and new results. Check observable definitions, flavor combinations, units, scheme, scale, and uncertainty conventions. If an uncertainty must be reconstructed, state the assumption once where readers can find it.
- When updating an existing plot, reuse its generating code, layout, and filename where possible. Prefer vector PDF. Verify the plotted data, uncertainty bars, and fit selections against the corresponding tables and text.

### Citations and Bibliography

- Cite primary sources that support the specific claim. Use reviews for broad context and historical synthesis, and original studies for particular derivations or results.
- Check the exact equation, figure, or passage. Distinguish a source for a convention or decomposition from a source that actually derives the claimed result. Identify any further inference as the authors' own.
- At the first overview of a method or research area, cite the relevant group of studies. Repeat citations when attributing specific findings; do not omit the overview citations merely to avoid repetition.
- At bibliography finalization, obtain BibTeX from INSPIRE-HEP and preserve the exported citation key and metadata. Check whether a proceedings contribution has a relevant full paper and whether a preprint has a published version. Prefer the relevant full or published paper when it supports the same claim.
- If a claim's source or publication status is uncertain, verify it and flag unresolved cases rather than inventing or silently altering bibliographic metadata.
- Rebuild the bibliography and check for missing citations, unresolved references, and title/style issues after changes.

### Whole-Paper Review

- Review the full argument after substantial edits. Check terminology, definitions, attribution, cross-references, figure/table order, and consistency between prose and displayed results.
- Check the compiled document at its intended reading size for clipped text, overfull lines, poor float placement, and unreadable figures.
- Keep technical reproducibility details in the manuscript only when they serve the reader's argument or are required to reproduce the result; otherwise place them in the appropriate supplementary material.

## Part II. Revising a Manuscript and Replying to Referees

### 1. Read the report against the submitted version

- Start with the original report, the submitted manuscript, and the current working draft. For each point, identify every request, what the referee already acknowledges, what the submitted paper said, and what the evidence supports. Resolve figure and equation numbers against the version the referee read.
- Preserve the referee's wording, order, and numbering. Keep unnumbered follow-ups with their parent point. Do not invent headings or silently recast a question. If asked what remains unanswered, quote the exact outstanding sentences.
- Track coverage while working. Distinguish a documented check, a new analysis, a change to the adopted result, a clarification, and a reasoned decision to retain the method. Verify when a check was performed before implying it informed the original choice. If the timing is unknown, describe the evidence without assigning a date or motive.

### 2. Choose a response to each request

| What the referee asks | How to respond |
|---|---|
| Why a method was chosen | Lead with the evidence that motivated the choice. Address the proposed alternative and what the comparison shows. Then identify the clarification added to the paper. |
| A change the authors accept | Acknowledge the specific advantage. Explain the previous choice briefly, what changed the decision, and the consequence for the result. Give comparable before-and-after values with their errors when the result changes. |
| A test, change, or error estimate the authors decline | State the decision and the scientific reason directly. Explain what the available check establishes, its limitations, and why that supports the decision at the current precision. |
| A missing detail, ambiguity, or typo | Thank the referee briefly when appropriate. Give the clarification or correction and its location. Group routine typo fixes when the report permits. |
| An overly strong claim | Preserve the supported finding and soften only the disputed inference. Use the measured precision to convey significance. Describe the change accurately in the reply. |

Use agreement only where the authors agree. Keep the tone courteous without exaggerated thanks, speculation about the referee's motives, or appeals to what others usually do. A justified decision to retain a method can fully answer a request.

### 3. Revise the paper for readers

- Put lasting scientific explanations where readers encounter the relevant choice or result. When an equation already defines the method, explain why it was chosen and what follows from it. Keep correspondence about the review process in the reply.
- Explain what each check establishes. For example, stability under varying a fit range tests sensitivity within a method. Agreement between methods tests a different assumption. Explain separately which comparison enters the uncertainty and why. Apply a criterion only where the analysis actually used it.
- When an alternative is much noisier, explain why its shift may be dominated by statistical fluctuations before describing the comparison used for the systematic estimate. Check for double counting. Distinguish fit weights from error propagation and direct tests from evidence based on a related observable.
- For indirect evidence, name the quantity actually tested, report the outcome, and explain why it informs the target quantity at its precision. Avoid claiming a quantitative bound from a proxy or interpreting a statistically unresolved effect as zero.
- For a Letter and a companion article, keep the main finding and essential qualification in the Letter. Put detailed tests, tables, and derivations in the longer paper where appropriate. Check that the two accounts agree.

### 4. Write the reply for the referee

- Open briefly with the manuscript identity, the version used for references, and the meaning of any markup. Follow the journal's instructions for a list of changes. Otherwise avoid repeating the same summary in the opening, individual replies, and closing.
- Answer the concern in the first sentence or two. Connect the evidence to the decision, then introduce the relevant manuscript change and its location. Distinguish existing text from newly added material. For example, if the referee asks whether a sensitivity was assessed **and** included in the uncertainty, give the outcome of the check and state how it enters the estimate or why it was excluded.
- Use a consistent quotation format for revised passages. Quote the shortest self-contained passage that answers the question, preserving the wording, paragraph breaks, and qualifications. Use an ellipsis only for a substantive omission. Check quotations against the final manuscript source after each relevant edit.
- Write the reply and the quotation for their respective audiences. Some overlap is useful. Avoid repeating a caption, enumerating every test, or copying numerical detail into the lead-in when the quotation already supplies it. Mention each alternative the referee specifically requested and give the outcome.
- Quote a shared criterion once per report. At subsequent points, explain briefly how it applies and refer to the relevant reply. When reports overlap, use a short cross-reference if the recipient can access it. Otherwise supply the essential answer locally. Address any additional question explicitly.
- Check references suggested by the referee. Cite relevant work where it supports the manuscript and use concise references in the reply. If expanding a literature comparison, distinguish results added to the figures, studies discussed individually, and reviews for broader coverage.

### 5. Maintain and verify the review files

- Follow the established review convention. For a shared single-source LaTeX draft, use one simple revision macro for each coherent addition. Preserve surrounding layout and line breaks. Where agreed, leave routine typo fixes, numerical updates, and replacement artwork unmarked. Restore unnecessary wording changes instead of hiding them by removing color.
- Keep coauthor notes brief and informal. Identify the specific uncertainty and the section to check. Leave assigned points open as agreed. Do not invent an analysis for a collaborator or flag an answered point as unfinished simply because the requested change was declined.
- Use stable manuscript labels and BibTeX keys while drafting. If a standalone reply shows temporary keys, explain them once to coauthors. At finalization resolve them against the correct compiled version, including any companion paper, and check every number. Avoid manually synchronized lookup files.
- Rebuild and inspect each affected manuscript and reply. Check all subquestions, quotations, source attributions, labels, and claims about changes. Compare central values, error components, methods, plots, and conclusions across documents. Check page breaks, clipped quotations, and markup. Before submission, remove internal notes and draft placeholders.
- Keep review edits local until synchronization is requested. Before syncing, compare with the current shared sources, preserve collaborators' edits, and inspect the exact changes and new files. Exclude build products, backups, and unrelated changes. Verify the resulting shared version.
