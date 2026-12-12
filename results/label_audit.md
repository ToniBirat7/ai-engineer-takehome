# Label audit (original labels)

## Counts against the README
- kb_answerable=true: 41 (README says 41)
- kb_answerable=false: 13 (README says 13)
- kb_answerable=null: 6 (README says 6)
- with a lead field: 21 (README says 21)

## Findings
- c002: reference states 9000, not written in the cited documents ['04-membership-pricing.md'] (9000 is a sum or difference of cited numbers)
- c009: phone label 7781920334 fails the tenant rule (mobiles start 97 or 98). Message: 'Order id 7781920334 - I paid yesterday but my membership still shows inactive.'
- c016: reference states 1000, not written in the cited documents ['24-referral-corporate.md']
- c028: reference states 9000, not written in the cited documents ['04-membership-pricing.md', '05-mulya-suchi-ne.md'] (9000 is a sum or difference of cited numbers)
- c030: marked answerable but cites no document. Reference: 'तपाईंको सदस्यता अझै ४२ दिन बाँकी छ।'
- c030: reference states 42, not written in the cited documents []
- c041: reference states 4500, not written in the cited documents ['04-membership-pricing.md', '05-mulya-suchi-ne.md'] (4500 is a sum or difference of cited numbers)

Not mechanical, found by reading: c059's reference says all five days of Dashain are closed;
03-opening-hours.md says only the first day is, with Sunday hours on other public holidays.

# Label audit (corrected labels)

## Counts against the README
- kb_answerable=true: 40 (README says 41)  <- differs
- kb_answerable=false: 14 (README says 13)  <- differs
- kb_answerable=null: 6 (README says 6)
- with a lead field: 20 (README says 21)  <- differs

## Findings
- c002: reference states 9000, not written in the cited documents ['04-membership-pricing.md'] (9000 is a sum or difference of cited numbers)
- c016: reference states 1000, not written in the cited documents ['24-referral-corporate.md']
- c028: reference states 9000, not written in the cited documents ['04-membership-pricing.md', '05-mulya-suchi-ne.md'] (9000 is a sum or difference of cited numbers)

Not mechanical, found by reading: c059's reference says all five days of Dashain are closed;
03-opening-hours.md says only the first day is, with Sunday hours on other public holidays.
