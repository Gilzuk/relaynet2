# Coded forwarding, matched metrics: שאלות אפשריות של הבוחנים

Source text for the backup slide "Matched metrics: likely examiner questions" (deck slide
`b-coded-questions`, slide 28, right after `coded`), as written by the author. The slide's notes hold a
condensed bilingual version (3,061 of the 4,000 characters allowed); this file keeps the full text.
Builders: `defense/deck-tools/coded_q_slide.py` (slide) and `defense/deck-tools/coded_q_notes.py` (notes).

## Check against the thesis (relaynet2-thesis, ch05_experiments.tex §5.5.1, thesis.pdf)

| Claim in the text | Thesis | Status |
|---|---|---|
| ZF: ỹ = y/h = x + n/h, noise variance σn²/\|h\|² | "noise variance 1/(2γ\|h\|²) per real axis, which changes from symbol to symbol" | Agrees (σn² = 1/(2γ) per axis) |
| Matched metric \|h\|²·\|ỹ − x\|² | "weights each squared residual by \|h\|², which is the same as decoding \|y − hx\|²" | Agrees |
| Fix at relay and destination; AF uses both hops | relay Viterbi \|h₁\|², soft relay BCJR 1/(2γ\|h₁\|²), destination \|h₂\|², "or for AF by the end-to-end variance, which requires both hops' gains" | Agrees |
| No retraining; both read-outs of the 756-parameter MLP | "the hard and soft read-outs of the 756-parameter MLP, unchanged and still given no channel gain" | Agrees |
| Hard s at argmax pₖ, soft Σ pₖsₖ | Appendix "Hard and soft read-outs": "Σₖ pₖsₖ replaces the hard argmax without retraining" | Agrees |
| 20 dB: 3 vs 2,667 bit errors; 1.0×10⁻⁶ vs 8.89×10⁻⁴; 889× | "3 errors in 3×10⁶ bits (1.0×10⁻⁶), against 2,667 for the soft MLP (8.9×10⁻⁴)"; Table 5.4 soft MLP 0.000889 plain / 0.001449 weighted | Agrees; 889 = 2,667 / 3 |
| Asymmetry; an MLP given reliability is future work | "a learned relay given \|h₁\| [was] not evaluated" | Agrees |
| Weighting matched to hop 2 only; mechanism not isolated | "consistent with giving high confidence to a wrong relay symbol on a strong second hop; that mechanism was not isolated by an ablation" | Agrees |
| Coded Mamba not rerun | "The Mamba-coded relay of the unweighted study was not rerun with matched metrics" | Agrees |
| 30 paired trials at each of six SNRs | "all six SNRs from 0 to 20 dB, in all 30 paired trials at each point (Wilcoxon p<10⁻⁵)" | Agrees |
| Pages 55–57, Table 5.4 | Printed pages 55–57 = PDF pages 68–70; Table 5.4 on printed page 56 | Agrees (printed page numbers) |

The text's closing advice suggests a hidden backup slide. The slide was added visible (as for
`b-vnet-questions`), because the deck skips hidden slides in presentation mode.

## Author's text

<div dir="rtl">

שאלות אפשריות של הבוחנים
1. מדוע פעולת ה-Zero-Forcing משנה את שונות הרעש?
האות המתקבל הוא:
\[ y=hx+n \]
לאחר Zero-Forcing:
\[ \tilde y=\frac{y}{h}=x+\frac{n}{h} \]
אם הספק הרעש המקורי הוא \(\sigma_n^2\), הספק הרעש לאחר החלוקה הוא:
\[ \sigma_{\mathrm{ZF}}^2=\frac{\sigma_n^2}{|h|^2} \]
לכן, ככל שמשרעת הערוץ קטנה יותר, הרעש לאחר החלוקה חזק יותר.
2. מה ההבדל בין המטריקה המקורית למטריקה המותאמת?
המטריקה המקורית:
\[ d_{\mathrm{unweighted}}(x)=|\tilde y-x|^2 \]
המטריקה המותאמת:
\[ d_{\mathrm{matched}}(x)=|h|^2|\tilde y-x|^2 \]
המטריקה המותאמת מעניקה משקל גבוה יותר לתצפיות אמינות ומשקל נמוך יותר לתצפיות רועשות.
3. האם התיקון בוצע רק במפענח ביעד?
לא. לפי סעיף 5.5.1 בעבודת המחקר, התיקון בוצע גם במפענח הקלאסי בממסר וגם במפענח ביעד.
בממסר נעשה שימוש ב-\(|h_1|^2\), וביעד ב-\(|h_2|^2\). עבור AF נעשה שימוש בשונות הרעש המצטברת של שני ההופים.
relaynet2_thesis.pdf

4. האם הרשתות אומנו מחדש בעקבות התיקון?
לא. שתי גרסאות הפלט של ה-MLP בעל 756 הפרמטרים השתמשו באותן משקולות. השינוי היה במטריקות הפענוח, ולא באימון הרשת.
5. מה ההבדל בין Hard MLP ל-Soft MLP?
בפלט הקשיח נבחר הסימבול בעל ההסתברות הגבוהה ביותר:
\[ \hat x_{\mathrm{hard}}=s_{\arg\max_k p_k} \]
בפלט הרך משודר ממוצע משוקלל של נקודות הקונסטלציה:
\[ \hat x_{\mathrm{soft}}=\sum_{k=1}^{4}p_ks_k \]
שתי הגרסאות משתמשות באותה רשת מאומנת.
6. מהו גודל היתרון של Block-DF ב-20 dB?
Matched Block-DF
3
שגיאות ביט
BER = \(10^{-6}\)
Soft MLP – התוצאה הטובה יותר
2,667
שגיאות ביט
BER = \(8.89\times10^{-4}\)
באותה נקודת SNR, ה-BER של Block-DF נמוך פי 889 מזה של ה-MLP הטוב יותר.
relaynet2_thesis.pdf

7. האם ההשוואה הוגנת?
קיימת אי-סימטריה במידע הזמין לשיטות. המפענח הקלאסי מקבל את משרעת הערוץ, בעוד שהרשת אינה מקבלת אותה במפורש. השוואה מול MLP המקבל גם את אמינות התצפיות היא כיוון טבעי למחקר עתידי.
8. מדוע שקלול האמינות אינו משפר בהכרח את ביצועי ה-MLP?
השקלול ביעד מביא בחשבון את אמינות ההופ השני בלבד. הוא אינו מתחשב בהסתברות שהממסר עצמו שידר סימבול שגוי. לכן, ייתכן שתינתן אמינות גבוהה לסימבול שגוי שהועבר בהופ שני איכותי.
זוהי פרשנות אפשרית המופיעה בעבודת המחקר, אך המנגנון לא בודד בניסוי.
relaynet2_thesis.pdf

9. האם ניתן להסיק שגם Mamba נחות מ-Block-DF?
לא. ממסר ה-Mamba המקודד לא נבדק מחדש עם מטריקות הפענוח המותאמות.
הערות חשובות לדיוק מדעי
לאחר אימות מול עבודת המחקר, ביצעתי מספר תיקונים ביחס להערות המקוריות:

* התיקון למטריקת הפענוח בוצע גם בממסר וגם ביעד, ולא רק ביעד.
* 2,667 השגיאות מתייחסות ל-Soft MLP עם מטריקת היעד הלא-משוקללת, שהיא התוצאה הטובה ביותר של ה-MLP ב-20 dB.
* ההשוואה כוללת 30 ניסויים מזווגים בכל אחת משש רמות ה-SNR.
* מטריקת היעד המשוקללת מותאמת להופ השני, אך אינה בהכרח המטריקה האופטימלית למערכת הכוללת שגיאות בממסר.

מקור בעבודת המחקר: סעיף 5.5.1, עמודים 55–57, טבלה 5.4.
מומלץ להכין שקף גיבוי מוסתר המציג את הפיתוח המתמטי של המטריקה המותאמת ואת תשע שאלות הבוחנים, משום שזהו אחד התיקונים המתודולוגיים המשמעותיים בעבודת המחקר.

</div>
