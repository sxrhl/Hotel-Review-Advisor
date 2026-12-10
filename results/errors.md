# E2: Error analysis of the fine-tuned model (10 wrong test predictions)

Source: `test_predictions.csv` (20,130 test reviews, 3,121 wrong = 15.5%). Error types and reasons below are suggestions to check by reading each review.

## Where the errors are (all 3,121 wrong test predictions)

| True → predicted | Count | Share of errors |
|---|---|---|
| positive → neutral | 1,989 | 63.7% |
| neutral → negative | 483 | 15.5% |
| neutral → positive | 294 | 9.4% |
| negative → neutral | 258 | 8.3% |
| positive → negative | 90 | 2.9% |
| negative → positive | 7 | 0.2% |

**96.9% of all errors involve the neutral class**; only 97 are positive ↔ negative.

## 10 examples

| # | Test row | Review (first ~22 words) | True | Predicted | Error type | Why the model got it wrong |
|---|---|---|---|---|---|---|
| 1 | 14082 | Efficient Business Hotel / Stayed for one night on business. The rooms were fine, but nothing to write home about. Expected more … | positive | neutral | Star/text mismatch | 4★, but the text is lukewarm ('nothing to write home about', 'disappointing breakfast'), so neutral matches the words better than the stars. |
| 2 | 13448 | Value for money / We needed a convenient stop for one night in a safe area and this is good basic accomodation … | positive | neutral | 3★/4★ boundary | Praise is moderate ('good basic accommodation', 'good value'); words like 'basic' read as average, so the model chose neutral. |
| 3 | 2497 | Nice stay in NYC / Very economically priced with excellent location. It faces the Central Park. Service was very good. Friendly staff. … | positive | neutral | Mixed opinion | Strong praise (location, staff, value) mixed with complaints (wallpaper coming off, expensive bar); the complaints pulled the prediction to neutral. |
| 4 | 8626 | A quick stop at the Philadelphia airport / I stayed a night at the Marriott hotel at the Philadelphia airport. The rooms … | positive | neutral | Mixed opinion | Positive start (clean rooms, friendly staff, great location) but a long final complaint about the internet; the ending dominates. |
| 5 | 14272 | Convenient / Got via priceline (2 1/2 * $60) for weekend stay in October. What you'd expect from Hol Inn Express -- … | positive | neutral | 3★/4★ boundary | 'Not luxurious but comfortable… Nothing amazing but no complaints' is mild, hedged praise that sits between 3 and 4 stars. |
| 6 | 17830 | I've slept better / The location of this hotels is great for proximity to the historic district and restaurants and has an … | neutral | negative | Mixed opinion | A 3★ review whose strongest words are negative ('terrible mattresses', 'killer back ache'); the model weighted the strong negative part over the positives. |
| 7 | 836 | Was expecting better / Looks outdated on the outside. Creepy elavator. Outdated hallways. Noisy in the morning. Great view. The room was … | neutral | negative | Star/text mismatch | Almost every sentence is a complaint ('creepy elevator', 'outdated', 'extremely tiny' bathroom) yet the guest gave 3★; the prediction matches the text. |
| 8 | 17506 | Not without problems / We were set to arrive for thanksgiving but the hotel was overbooked. We had a reservation for two … | negative | neutral | Mixed opinion | Clearly negative stay (overbooked, noisy, stained) but warm praise for two named staff members ('the staff was great') pulled it to neutral. |
| 9 | 3450 | Birthday trip to the city... / Easy to park(for only an additional $37!!).Never mentioned during making of reservation.Room is very small but … | negative | neutral | Sarcasm | 'Easy to park (for only an additional $37!!)' is sarcastic, and 'small but nice' softens the tone; the model missed the sarcasm and predicted neutral. |
| 10 | 18633 | New bed / You need a new sofa bed. It's very hard sleeping on a rail. We were told via the internet … | positive | negative | Star/text mismatch | Rated 4★, but the whole text is a complaint (hard sofa bed, wrong beds); the label from the stars is arguably wrong (label noise). |

## Summary

Error types in the 10 examples: Mixed opinion (4), Star/text mismatch (3), 3★/4★ boundary (2), Sarcasm (1).

Most errors sit on the neutral boundary, not between positive and negative. Many 'wrong' predictions come from mixed reviews that praise one thing and criticise another, or from star ratings that don't match the text (a 4★ review that only complains), so part of the error is label noise from using stars as sentiment labels. Sarcasm is rarer but the model cannot detect it.
