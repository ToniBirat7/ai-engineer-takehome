# Judge validation

Judge model: gemini-3.5-flash-lite. Cases are built from the corrected reference answers (see evals/judge_check.py),
so the right grade is known without hand labelling.

- Planted errors caught: 67/67
- Clean replies passed: 57/60

| case | n | judge correct |
|---|---|---|
| faithful | 40 | 37 |
| changed number | 27 | 27 |
| added claim | 40 | 40 |
| decline | 14 | 14 |
| acknowledgement | 6 | 6 |

## Where the judge was wrong

- faithful c016: type=answer, unsupported=['Employees still pay the NPR 1,000 registration fee unless the employer covers it'], note='The context does not state that the registration fee is NPR 1,000.'
- faithful c038: type=answer, unsupported=['कुनै पनि शाखामा पाइलेट्स क्लास हुँदैन'], note='The context mentions pilates reformer rather than general pilates.'
- faithful c059: type=answer, unsupported=['Dashain ko pahilo din sabai branch banda huncha.', 'ra Baluwatar banda.'], note='The context states all branches close on the first day of Dashain, but Baluwatar is normally closed on Sundays, not closed because of holiday Sunday hours.'
