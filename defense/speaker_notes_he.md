# טקסט לתרגול ההגנה (Speaker Notes)

זה הטקסט של ה־Speaker Notes כפי שהוא במצגת (Slides artifact, גרסה 130) וב־`RelayNet_Defense.pptx`, כולל העריכות שלך מהעורך. 
רשימת הבדיקה `speaker_notes_validation.md` מתייחסת לנוסח של גרסה 54.

## 1. Deep Learning Architectures for Two-Hop Relay Communication

<p dir="rtl">בוקר טוב לכולם, ותודה שבאתם. שמי גיל צוקרמן, ואני אציג את עבודת התזה שלי, שנעשתה בהנחיית ד״ר אנטולי חינה.</p>
<p dir="rtl">העבודה עוסקת בשאלה מעשית: מתי באמת שווה לשים רשת נוירונים קטנה בממסר, במקום שיטה קלאסית? ואיך התשובה תלויה במה שהממסר יודע על הערוץ, ובכמה חישוב הוא יכול להרשות לעצמו?</p>
<p dir="rtl">מבנה ההרצאה עוקב אחרי השאלה הזו. אתחיל בהשוואה מבוקרת על ערוץ בלי זיכרון, שבה הדבר היחיד שמשתנה הוא הממסר. משם אעבור לחלק המרכזי: ערוצים עם זיכרון, ומצבים שבהם יש רק מידע חלקי על הערוץ. אחר כך אדבר על עלות החישוב ועל קידוד, ואסיים במה שהעבודה מראה, ואיפה זה נגמר.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Good morning, everyone. My name is Gil Zukerman, and I&#x27;m presenting my M.Sc. thesis, supervised by Dr. Anatoly Khina.</p>
<p dir="ltr">The thesis asks a practical question: when does a small neural network at a relay actually beat the classical methods, and how does the answer depend on what the relay knows about the channel, and on how much computation it can afford?</p>
<p dir="ltr">I&#x27;ll start with a controlled comparison on a memoryless channel. Then comes the main part, channels with memory and limited channel information. After that I&#x27;ll look at cost and coding, and I&#x27;ll close with what the evidence supports and where it stops.</p>

## 2. Research question

<p dir="rtl">זו שאלת המחקר, בניסוח שמופיע בתקציר: מתי ממסר נלמד קטן משפר את קווי הבסיס הקלאסיים שיושמו, ואיך ההשוואה תלויה במידע על הערוץ ובעלות החישוב.</p>
<p dir="rtl">הנקודה החשובה בניסוח היא המילה ״שיושמו״. כל הטענות שאציג הן על השיטות שהרצתי בפועל, ולא על כל שיטה קלאסית שאפשר לתכנן.</p>
<p dir="rtl">כדי לענות על השאלה, ביצעתי שלוש קבוצות של ניסויים.</p>
<p dir="rtl">1. הראשונה, בפרק 5, היא ההשוואה הבסיסית: ערוץ בלי זיכרון ושמונה ממסרים, כשרק הממסר משתנה. זה הניסוי היחיד שמבוקר עד הסוף, והוא בודק את השערות 1 עד 4.</p>
<p dir="rtl">2. השנייה, בפרק 6, היא התרומה המרכזית: לערוץ יש זיכרון, עיוות או מידע חלקי, והממסרים הנלמדים עומדים מול גלאים שמכירים את מודל הערוץ. זו השערה 5.</p>
<p dir="rtl">3. הקבוצה השלישית היא מחקר משלים על קידוד, כמות חישוב ועיכוב החלטה.</p>

<p dir="rtl">חשוב לי להדגיש כבר בהתחלה: אלה שלושה מחקרים נפרדים, ולא ניסוי אחד גדול. לכן צריך לקרוא כל תוצאה בהקשר של הניסוי שממנו היא הגיעה.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Here is the research question, as it appears in the abstract.</p>
<p dir="ltr">The word &quot;implemented&quot; matters. Every claim I make is about the methods I actually ran, not about every classical method one could design.</p>
<p dir="ltr">I answer it with three groups of experiments.</p>
<p dir="ltr">Chapter 5 is the canonical comparison: a memoryless fading channel and eight relays, where only the relay changes. It is the one fully controlled experiment, and it tests Hypotheses 1 to 4.</p>
<p dir="ltr">Chapter 6 is the principal contribution. The channel has memory, distortion, or limited channel information, and the learned relays face model-based detectors. That is Hypothesis 5.</p>
<p dir="ltr">The third group is supplementary: coding, arithmetic and decision delay.</p>
<p dir="ltr">These are separate studies, not one ablation, so each result should be read in its own setting.</p>

## 3. Closest prior work: ViterbiNet keeps the trellis, the relays here have none

<p dir="rtl">העבודה המחקרית הקודמת הקרובה ביותר למחקר הנוכחי היא ViterbiNet. מדובר במקלט (Receiver) לזיהוי רצפים (Sequence Detection), המשמר את הרקורסיה של אלגוריתם ויטרבי (Viterbi), ולומד מתוך הנתונים את פונקציות הנראות (Likelihoods) המשולבות בתהליך. גישה זו מקנה לו עמידות בפני אי-ודאות בערוץ התקשורת (Channel Uncertainty), תוך שמירה על העלות החישובית הכרוכה בשימוש בסריג (Trellis).</p>

<p dir="rtl">ההגדרה של הבעיה במחקר הנוכחי שונה בשני היבטים. ראשית, המיפוי הנלמד ממוקם בתחנת ממסר (Relay). הפלט שלו עובר נרמול הספק ומשודר דרך ערוץ שני, המאופיין ברעש. לפיכך, פונקציית המטרה היא שיעור שגיאות הסיביות (Bit Error Rate – BER) ביעד (Destination), אשר שווה לשיעור השגיאות של הממסר עצמו רק כאשר הממסר מקבל החלטות קשיחות (Hard Decisions).</p>

<p dir="rtl">שנית, בממסרים הנלמדים במחקר הנוכחי אין כלל שימוש בסריג (Trellis). במקום זאת, הם מבוססים על פונקציות מיפוי בחלון הזזה (Sliding-Window Maps).</p>

<p dir="rtl">לפיכך, התרומה של המחקר היא השוואת ביצועים אמפירית (Measured Comparison), ולא הצגת עיקרון חדש: נבחנות מספר משפחות של ארכיטקטורות תחת מגבלות מוגדרות של מספר הפרמטרים (Parameter Budgets). העלות החישובית נמדדת באמצעות השהיית ההחלטה (Decision Delay) ומספר פעולות הכפל לכל סימבול (Multiplications per Symbol). בנוסף, בערוץ ISI נבחן ממסר MAP סקלרי (Scalar MAP Relay), המאפשר להבחין בין השיפור המתקבל מבחירת כלל החלטה טוב יותר לכל סימבול בנפרד לבין השיפור המחייב שימוש בהקשר זמני (Temporal Context).</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">The closest prior work is ViterbiNet. It is a receiver for sequence detection that keeps the Viterbi recursion and learns the likelihoods inside it from data. That makes it robust to channel uncertainty, while it keeps the cost of the trellis.</p>
<p dir="ltr">My setting differs in two ways. First, the learned map sits at a relay. Its output is power-normalized and sent over a second noisy hop, so the objective is the bit error rate at the destination, which equals the relay&#x27;s own error rate only when the relay makes hard decisions. Second, my learned relays have no trellis at all. They are sliding-window maps.</p>
<p dir="ltr">So the contribution is a measured comparison, not a new principle: several architecture families under declared parameter budgets, cost counted as decision delay and multiplications per symbol, and on the ISI channel, a scalar MAP relay that separates what a better per-symbol rule buys from what needs temporal context.</p>
<p dir="ltr">If asked why ViterbiNet is not a baseline: it was outside the scope I set, which compares windowed learned relays with classical detectors. It is the natural next baseline, and the conclusions slide says what I would test.</p>

## 4. Two hops, one half-duplex relay, no direct link

<p dir="rtl">המערכת כוללת מקור (Source), ממסר אחד (Relay) הפועל במצב Half-Duplex ויעד (Destination), ללא ערוץ תקשורת ישיר בין המקור ליעד. הממסר קולט בחריץ זמן אחד ומשדר בחריץ הזמן הבא.</p>

<p dir="rtl">הממסר מבצע שלושה שלבים: תחילה, הוא מפעיל אקוליזציה מסוג Zero-Forcing על האות המתקבל, באמצעות חלוקה במקדם הערוץ של ההופ הראשון. לאחר מכן, הוא מפעיל את פונקציית הממסר, שיכולה להיות AF, DF או ממסר נלמד. לבסוף, הוא מנרמל את ההספק של בלוק האות לפני השידור. גם היעד מבצע אקוליזציה מסוג Zero-Forcing ובוחר את הסימבול הקרוב ביותר.</p>

<p dir="rtl">בתצורת הבסיס (Canonical Setup), האות הוא QPSK עם קידוד Gray, ללא קידוד לתיקון שגיאות. ערוץ ה-Fading מתפלג Rayleigh, ומוגרל מחדש בכל סימבול בשני ההופים. שני ההופים פועלים באותו SNR. הפרמטר היחיד המשתנה בין הניסויים הוא פונקציית הממסר.</p>

<p dir="rtl">פרט נוסף שחשוב לזכור: הממסרים הנלמדים מעבדים בנפרד את הרכיבים In-Phase ו-Quadrature, אינם מקבלים מידע על משרעת הערוץ (Channel Magnitude), ואומנו על אותות BPSK בתנאי רעש לבן, ולא על ערוץ התקשורת הנבחן במחקר זה. כל אחד מהצירים מנורמל להספק יחידה (Unit Power), ורעש ההופ השני נקבע בהתאם להספק הנמדד, כך שכל הממסרים פועלים באותו SNR.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">The system has a source, one half-duplex relay and a destination, with no direct link. The relay listens in one time slot and transmits in the next.</p>
<p dir="ltr">The relay zero-forces what it receives, dividing by the first-hop channel, applies its relay function, and normalizes the block power before transmitting. The destination zero-forces as well and picks the nearest symbol.</p>
<p dir="ltr">In the canonical setup the signal is uncoded Gray-coded QPSK, Rayleigh fading is redrawn every symbol on both hops, and both hops have the same SNR. Only the relay function changes.</p>
<p dir="ltr">One detail to keep in mind: the learned relays process the in-phase and quadrature parts separately, never see the channel magnitude, and were trained on BPSK in white noise, not on this channel. Each axis is normalized to unit power, and the second-hop noise is set from the measured power, so every relay operates at the same SNR.</p>

## 5. From zero parameters to 26,179

<p dir="rtl">אלה שמונת הממסרים שהשוויתי, החל מממסרים ללא פרמטרים ועד לממסר הכולל כ־26,179 פרמטרים.</p>

<p dir="rtl">שניים מהם הם ממסרים קלאסיים, שאינם כוללים פרמטרים נלמדים. ממסר Amplify-and-Forward (AF) מעביר את האות הלאה, כולל הרעש שנקלט. לעומתו, ממסר Decode-and-Forward (DF) מחליט איזה סימבול שודר ומשדר עותק נקי שלו.</p>

<p dir="rtl">ששת הממסרים האחרים הם ממסרים נלמדים: רשת MLP הכוללת 169 פרמטרים ומשתמשת בחלון של חמש דגימות; ממסר היברידי, המפעיל MLP ייעודי שלו ב־SNR נמוך ועובר למנגנון DF ב־SNR גבוה; ממסר VAE (Variational Autoencoder), המייצג את הגישה הגנרטיבית; Transformer; וכן גרסאות מפושטות של Mamba ושל Mamba-2, המשתמשות רק בשש מתוך 11 הדגימות בחלון.</p>

<p dir="rtl">נקודה חשובה המשותפת לכל הממסרים הנלמדים היא שכל אחד מהם אומן פעם אחת בלבד, על אותות BPSK בתנאי רעש לבן, באמצעות פונקציית הפסד MSE* ובמשך 100 אפוקים. לאחר האימון, כל הממסרים הופעלו ללא כל שינוי נוסף.</p>

<p dir="rtl">בנוסף, מימשתי ממסר תשיעי המבוסס על Conditional GAN (cGAN), אך הוא לא נכלל בהערכת הביצועים.</p>
<p dir="ltr">---------------------------------------------------------------------------------------------------------------------------</p>

<p dir="rtl">מדוע נבחרה פונקציית MSE?</p>
<p dir="rtl">נבחרה פונקציית MSE משום שהממסרים הנלמדים הוגדרו כמערכות המבצעות מיפוי מאות לסימבול (Signal-to-Symbol Mapping), ולא כמסווגים הסתברותיים (Probabilistic Classifiers).</p>

<p dir="rtl">מטרת האימון הייתה לשחזר את סימבול ה-BPSK ששודר מתוך תצפית רועשת. פונקציית MSE מספקת פונקציית הפסד טבעית לבעיית רגרסיה מסוג זה, ומאפשרת להשתמש בהליך אימון אחיד עבור כל הארכיטקטורות.</p>

<p dir="rtl">גם Cross-Entropy הייתה יכולה להיות חלופה תקפה, אילו הרשתות היו מוגדרות כך שהפלט שלהן ייצג הסתברויות של הסימבולים. עם זאת, השוואה בין פונקציות ההפסד הללו הייתה מחוץ לתחום המחקר הנוכחי.</p>
<p dir="rtl">ניסוי הקידוד</p>
<p dir="rtl">אותם מודלים של ממסרים, שאומנו באמצעות MSE, שימשו גם בניסוי הקידוד, ללא אימון מחדש.</p>

<p dir="rtl">בחרנו במכוון להשאיר את פונקציות הממסר הנלמדות ללא שינוי, כדי להעריך את יכולת ההכללה שלהן (Generalization) לתרחיש תקשורת הכולל קידוד.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">These are the eight relays, from zero parameters to about twenty-six thousand.</p>
<p dir="ltr">Two are classical and have no parameters. Amplify-and-forward passes the signal on, noise included. Decode-and-forward decides which symbol was sent and transmits a clean copy.</p>
<p dir="ltr">Six are learned: a 169-parameter MLP with a five-sample window; a hybrid that runs its own MLP at low SNR and switches to DF at high SNR; a variational autoencoder; a Transformer; and simplified versions of Mamba and Mamba-2, which use only six of the eleven samples in their window.</p>
<p dir="ltr">Each learned relay was trained once, on BPSK in white noise, and then used unchanged. A ninth relay, a conditional GAN, was implemented but not evaluated.</p>

<p dir="ltr">MSE Has being chosen because the learned relays were formulated as signal-to-symbol mappings rather than probabilistic classifiers. The objective during training was to reconstruct the transmitted BPSK symbol from a noisy observation. MSE provides a natural regression objective for this task and allows us to use a consistent training procedure across all architectures. Cross-entropy would also be a valid alternative if the networks were formulated to output symbol probabilities. However, comparing these loss functions was outside the scope of this study.</p>

<p dir="ltr">The same MSE-trained relay models were used in the coding experiment without retraining. We deliberately kept the learned relay functions fixed, in order to evaluate their generalization to the coded communication setting.</p>

## 6. AF and DF: two classical relays, no parameters

<p dir="rtl">נתחיל בשני הממסרים הקלאסיים. לאף אחד מהם אין פרמטרים נלמדים, ושניהם פועלים על דגימה אחת בכל פעם, לאחר ביצוע Zero-Forcing.</p>
<p dir="ltr">AF – Amplify-and-Forward</p>

<p dir="rtl">ממסר AF מעביר את הדגימה כפי שהיא, כולל הרעש, ומכפיל את כל הבלוק של 5,000 סימבולים במקדם הגבר משותף, כך שההספק הממוצע יהיה 1, בהתאם למשוואה 4.8.</p>

<p dir="rtl">הבעיה בגישה הזאת היא שבתנאי Rayleigh Fading, הספק הערוץ הרגעי יכול לקבל ערכים קטנים מאוד. במצבים של דעיכה עמוקה (Deep Fading), החלוקה במקדם הערוץ במסגרת ה-Zero-Forcing גורמת להגברה משמעותית של הרעש. מבחינה מתמטית, התוחלת של ההופכי של הספק הערוץ היא אינסופית, אף שהספק הערוץ הממוצע עצמו סופי.</p>

<p dir="rtl">כתוצאה מכך, אפילו מספר קטן של דגימות שבהן הרעש הוגבר משמעותית עלול להגדיל את ההספק הנמדד של הבלוק כולו. כדי לשמור על הספק שידור ממוצע של 1, מקדם ההגבר המשותף קטן, ולכן גם הדגימות שהתקבלו בתנאי ערוץ טובים נחלשות. כתוצאה מכך, ביצועי הממסר תלויים גם באורך הבלוק.</p>
<p dir="ltr">DF – Decode-and-Forward</p>

<p dir="rtl">ממסר DF בוחר את נקודת ה-QPSK הקרובה ביותר ומשדר אותה מחדש, ללא הרעש שהתקבל. עם זאת, אין כאן קוד לתיקון שגיאות, ולכן שגיאה בהופ הראשון מועברת להופ השני.</p>

<p dir="rtl">מכאן נובעת משוואה 2.4: ביט יהיה שגוי ביעד אם בדיוק אחד משני ההופים הופך אותו. בהנחה ששני ההופים בלתי תלויים והסתברות השגיאה זהה בשניהם, מתקבלת הסתברות שגיאה של:</p>
<p dir="ltr">P(end-to-end)=2p(1-p)</p>
<p dir="ltr">-----------------------------------------------------------------------------------------</p>
<p dir="rtl">אם ישאלו האם מימוש ה-AF היה חלש מדי</p>
<p dir="rtl">במידה מסוימת, כן. המימוש הזה רגיש במיוחד לאירועי דעיכה עמוקה בגלל השילוב בין Zero-Forcing לנרמול ההספק ברמת הבלוק.</p>

<p dir="rtl">לכן בחנתי גם מימושים קונבנציונליים של AF עם הגבר קבוע (Fixed-Gain AF) ועם הגבר משתנה (Variable-Gain AF). בהשוואה למימושים אלו, היתרון של ה-MLP מצטמצם לכ-0.3 עד 0.7 נקודות אחוז בלבד, בהנחה שמדובר בהפרש מוחלט ב-BER.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">First, the two classical relays. Neither has parameters, and both work on one zero-forced sample at a time.</p>
<p dir="ltr">AF forwards that sample as it is, noise included, and scales the whole 5,000-symbol block to unit average power. Under Rayleigh fading, one over the channel power has an infinite mean, so a few deep fades set that gain, and the result depends on the block length.</p>
<p dir="ltr">DF picks the nearest Gray-QPSK point and sends it clean. With no channel code, a first-hop error goes straight through to the destination, which is why the two-hop error probability is two P times one minus P.</p>
<p dir="ltr">If asked whether AF was too weak: partly yes. I also ran conventional fixed-gain and variable-gain AF, and the MLP&#x27;s margin over them is only 0.3 to 0.7 percent.</p>

## 7. MLP: 169 parameters over a 5-sample window

<p dir="ltr">### **MLP – Multi-Layer Perceptron**</p>

<p dir="rtl">ה-MLP הוא הממסר הנלמד הפשוט ביותר מבין הממסרים שנבחנו. הרשת מקבלת חמש דגימות של הרכיב הממשי או של הרכיב המדומה של האות המתקבל. היא כוללת שכבה נסתרת אחת של 24 נוירונים עם פונקציית אקטיבציה ReLU, ונוירון יחיד בשכבת היציאה עם פונקציית אקטיבציה tanh. בסך הכול, הרשת כוללת 169 פרמטרים נלמדים, בהתאם למשוואה 2.9.</p>

<p dir="rtl">הרשת מעבדת את הדגימה הנוכחית ואת שתי הדגימות השכנות מכל צד, ומפיקה אומדן רך (Soft Estimate) של הרכיב המשודר, שערכו המקורי הוא פלוס 1 או מינוס 1. הרכיב הממשי (In-Phase) והרכיב המדומה (Quadrature) מעובדים בנפרד באמצעות אותה רשת ובאותן משקולות, כפי שמתואר במשוואה 4.16.</p>

<p dir="rtl">כדי להבין מה הרשת לומדת, ניתן להסתכל על התוחלת המותנית (Posterior Mean) של סימבול BPSK בהינתן תצפית בתנאי רעש גאוסי:</p>

<p dir="ltr">E[X|Y=y]=tanh(y/sigma^2)</p>

<p dir="ltr">\\[ \mathbb{E}[X\mid Y=y]=\tanh\left(\frac{y}{\sigma^2}\right) \\]</p>

<p dir="rtl">כאשר \\(\sigma^2\\) היא שונות הרעש.</p>

<p dir="rtl">פונקציה זו מתארת מעבר רך בין מינוס 1 לפלוס 1. ככל ששונות הרעש קטנה, המעבר נעשה חד יותר ומתקרב להחלטה קשיחה, בדומה לממסר DF. הרשת לומדת מיפוי לא-ליניארי מהסוג הזה מתוך נתוני האימון.</p>

<p dir="rtl">חשוב להדגיש שהרשת אינה מקבלת באופן ישיר מידע על משרעת הערוץ (Channel Magnitude), אך פעולת ה-Zero-Forcing שמתבצעת לפני הכניסה לרשת כן משתמשת במקדם הערוץ.</p>

<p dir="rtl">הרשת אומנה פעם אחת בלבד, באמצעות פונקציית ההפסד MSE, בהתאם למשוואה 2.8, על 25,000 דגימות BPSK ברמות SNR של 5, 10 ו-15 dB. לאחר האימון, הרשת הופעלה ללא כל שינוי במשקולות וללא אימון מחדש על אותות QPSK בתנאי Rayleigh Fading.</p>

<p dir="rtl">### **אם ישאלו מדוע הרשת קטנה כל כך**</p>

<p dir="rtl">בדקנו את ההשפעה של גודל הרשת ומצאנו שבתרחישים שנבחנו, אורך חלון הדגימות השפיע על הביצועים יותר ממספר הפרמטרים הנלמדים. לכן, העדפנו להשתמש ברשת קטנה ופשוטה, המאפשרת לשמור על מורכבות חישובית נמוכה. ראה שקף 19</p>

<p dir="ltr">English:</p>
<p dir="ltr">MLP – Multi-Layer Perceptron</p>
<p dir="ltr">The MLP is the simplest learned relay. It takes five samples of either the real or the imaginary component of the received signal as input, has a hidden layer of 24 ReLU units, and a single tanh output. That is 169 trainable parameters in total, as shown in Equation 2.9.</p>

<p dir="ltr">It processes the current sample and two neighbouring samples on each side, producing a soft estimate of the transmitted component, whose original value is either +1 or −1. The same network, with the same weights, is applied independently to the real (in-phase) and imaginary (quadrature) components, as shown in Equation 4.16.</p>

<p dir="ltr">The motivation comes from the posterior mean of BPSK in Gaussian noise:</p>

<p dir="ltr">E[X|Y=y]=tanh(y/sigma^2)</p>

<p dir="ltr">\[</p>
<p dir="ltr">\mathbb{E}[X\mid Y=y]=\tanh\left(\frac{y}{\sigma^2}\right)</p>
<p dir="ltr">\]</p>

<p dir="ltr">This function represents a soft threshold that becomes sharper as the noise variance decreases. The network learns a nonlinear mapping of this kind from the training data.</p>

<p dir="ltr">The network does not receive the channel magnitude directly, although the preceding zero-forcing operation uses the channel coefficient.</p>

<p dir="ltr">It was trained only once using the MSE loss function, as shown in Equation 2.8, on 25,000 BPSK samples at SNR levels of 5, 10, and 15 dB. It was then applied unchanged to QPSK under Rayleigh fading.</p>
<p dir="ltr">If asked why the network is so small</p>
<p dir="ltr">The network-size study showed that, in the evaluated scenarios, the window length was more important than the number of trainable parameters. Therefore, a compact architecture was chosen to maintain low computational complexity.</p>

## 8. Hybrid: the MLP below a 5 dB switch, DF above it

<p dir="rtl">הממסר ההיברידי – Hybrid Relay</p>
<p dir="rtl">הממסר ההיברידי משלב בין ממסר נלמד מסוג MLP לבין ממסר קלאסי מסוג DF.</p>
<p dir="rtl">עבור כל בלוק, ובנפרד עבור הרכיב הממשי והרכיב המדומה של האות, הממסר משערך את ה-SNR על סמך ההספק הנמדד לאחר ביצוע Zero-Forcing.</p>
<p dir="rtl">פעולת ה-Zero-Forcing מבטלת את השפעת מקדם הערוץ על רכיב האות הרצוי, ולכן הספקו חוזר לערכו המקורי, שהוא 1. עם זאת, האות עדיין מכיל רעש, שהושפע מהחלוקה במקדם הערוץ. לכן, ההפרש בין ההספק הנמדד לבין הספק האות המקורי משמש כאומדן להספק הרעש.</p>
<p dir="rtl">בהתאם לכך, ה-SNR המשוערך מתקבל מהנוסחה:</p>
<p dir="ltr">SNR^=1/(Pzf-1)</p>
<p dir="ltr">\[</p>
<p dir="ltr">\widehat{\mathrm{SNR}}=\frac{1}{P_{\mathrm{ZF}}-1}</p>
<p dir="ltr">\]</p>
<p dir="rtl">כאשר \(P_{\mathrm{ZF}}\) הוא ההספק הנמדד לאחר ביצוע Zero-Forcing ולפני נרמול ההספק.</p>

<p dir="rtl">הממסר משווה את ה-SNR המשוערך לסף קבוע של 5 dB. כאשר ה-SNR המשוערך נמוך מהסף, הממסר מפעיל רשת MLP משלו, בעלת אותה ארכיטקטורה של 169 פרמטרים, שאומנה ברמות SNR של 2, 4 ו-6 dB. כאשר ה-SNR המשוערך גבוה מהסף, הממסר עובר לשיטת DF.</p>

<p dir="rtl">הרעיון מאחורי הממסר ההיברידי נובע ישירות מהשערות המחקר הראשונה והשנייה. הציפייה הייתה שהממסרים הנלמדים יספקו יתרון ברמות SNR נמוכות, ואילו ממסר DF יספק ביצועים טובים יותר ברמות SNR גבוהות.</p>

<p dir="rtl">אם השערות אלו נכונות, אף אחת משתי הגישות אינה בהכרח עדיפה לאורך כל תחום ה-SNR. לכן, באמצעות מנגנון מעבר פשוט, הממסר ההיברידי נועד לנצל את היתרונות של שתי הגישות.</p>

<p dir="rtl">חשוב להדגיש שה-SNR המשוערך לאחר Zero-Forcing אינו זהה ל-SNR המקורי של ערוץ ה-Rayleigh Fading, מכיוון שפעולת החלוקה במקדם הערוץ משנה את הספק הרעש. לכן, למרות שסף המעבר נקבע ל-5 dB, בתוצאות הניסוי המעבר בפועל מתרחש בתחום שבין 6 ל-8 dB ביחס ל-SNR המקורי של הערוץ.</p>
<p dir="ltr">------------------------</p>
<p dir="rtl">אם ישאלו מדוע נבחר סף של 5 dB</p>
<p dir="rtl">הסף נקבע מראש ולא הותאם לתוצאות הניסוי. מטרת המחקר לא הייתה למצוא את סף המעבר האופטימלי, אלא לבחון האם מנגנון מעבר פשוט בין ממסר נלמד לבין ממסר קלאסי יכול לנצל את היתרונות של שתי הגישות.</p>
<p dir="rtl">אם ישאלו האם Zero-Forcing מבטיח הספק יחידה</p>
<p dir="rtl">לא. פעולת ה-Zero-Forcing מבטלת את השפעת מקדם הערוץ על רכיב האות הרצוי, אך אינה מנרמלת את הספק האות הכולל, המכיל גם רעש. נרמול ההספק מתבצע בנפרד, לאחר הפעלת פונקציית הממסר ולפני השידור להופ השני.</p>
<p dir="rtl">נקודה חשובה להגנה</p>
<p dir="rtl">שערוך ה-SNR הוא היוריסטי (Heuristic), ולא שערוך מדויק של ה-SNR בערוץ Rayleigh Fading.</p>

<p dir="rtl">הנוסחה מניחה שהספק האות המקורי הוא 1 לכל רכיב בנפרד. בנוסף, כדאי לוודא כיצד הקוד מטפל במקרים שבהם ההספק הנמדד בבלוק קטן מ-1 או שווה לו, וכיצד מתבצעת ההמרה של ה-SNR המשוערך ל-dB לפני ההשוואה לסף.</p>

<p dir="ltr">Hybrid Relay</p>
<p dir="ltr">The hybrid relay combines a learned MLP relay with a classical DF relay.</p>
<p dir="ltr">For each block, and separately for the real and imaginary components of the signal, the relay estimates the SNR from the measured power after zero-forcing. Zero-forcing compensates for the effect of the channel coefficient on the desired signal component, restoring its original unit power. However, the signal still contains noise that has been affected by the division by the channel coefficient. Therefore, the difference between the measured power and the original signal power is used as an estimate of the noise power.</p>
<p dir="ltr">The estimated SNR is given by:</p>
<p dir="ltr">where \(P_{\mathrm{ZF}}\) is the measured power after zero-forcing and before power normalization.</p>

<p dir="ltr">The relay compares the estimated SNR with a fixed threshold of 5 dB. Below this threshold, it uses its own MLP, with the same 169-parameter architecture, trained at SNR levels of 2, 4, and 6 dB. Above the threshold, it switches to DF.</p>

<p dir="ltr">The motivation for this design follows directly from Hypotheses 1 and 2. Learned relays were expected to perform better at low SNR, whereas DF was expected to perform better at high SNR.</p>

<p dir="ltr">If these hypotheses hold, neither approach is necessarily superior across the entire SNR range. The hybrid relay is therefore designed to exploit the advantages of both approaches through a simple switching mechanism.</p>

<p dir="ltr">One important caveat is that the estimated SNR after zero-forcing is not the same as the nominal SNR of the Rayleigh fading channel, because dividing by the channel coefficient affects the noise power. Therefore, although the threshold is set to 5 dB, the observed transition occurs between 6 and 8 dB in terms of the nominal channel SNR.</p>


## 9. VAE: 1,777 parameters and an 8-number latent

<p dir="ltr">VAE – Variational Autoencoder</p>
<p dir="rtl">ה-VAE הוא הממסר המבוסס על מודל גנרטיבי. הרשת כוללת 1,777 פרמטרים נלמדים ופועלת על חלון של שבע דגימות, בנפרד עבור הרכיב הממשי והרכיב המדומה של האות.</p>

<p dir="rtl">הרשת מורכבת משני חלקים עיקריים: Encoder ו-Decoder.</p>

<p dir="rtl">ה-Encoder מעבד את חלון הדגימות באמצעות שתי שכבות של 32 ו-16 נוירונים, ומפיק את הפרמטרים של התפלגות במרחב סמוי (Latent Space) בעל שמונה ממדים — וקטור ממוצעים ווקטור המתאר את השונויות.</p>

<p dir="rtl">ה-Decoder מקבל את הייצוג הסמוי (Latent Representation), מעבד אותו באמצעות שתי שכבות של 16 ו-32 נוירונים, ומפיק אומדן רך של הסימבול המשודר.</p>

<p dir="rtl">במילים אחרות, הרשת לומדת ייצוג סמוי של חלון הדגימות הרועשות, ומשתמשת בו כדי לשחזר את הסימבול המקורי ללא הרעש.</p>

<p dir="rtl">המשוואות המוצגות בשקף הן משוואות 2.11, 2.12 ו-2.14 מתוך העבודה, המתארות את ה-ELBO, את פונקציית ההפסד של ה-VAE ואת שיטת ה-Reparameterization.</p>

<p dir="rtl">במהלך האימון, הרשת דוגמת וקטור מתוך ההתפלגות במרחב הסמוי באמצעות:</p>
<p dir="ltr">\[</p>
<p dir="ltr">\mathbf{z}=\boldsymbol{\mu}</p>
<p dir="ltr">+\boldsymbol{\sigma}\odot\boldsymbol{\epsilon},</p>
<p dir="ltr">\qquad</p>
<p dir="ltr">\boldsymbol{\epsilon}\sim\mathcal{N}(0,I)</p>
<p dir="ltr">\]</p>

<p dir="rtl">לעומת זאת, בשלב השימוש (Inference), הרשת משתמשת ישירות בווקטור הממוצעים:</p>
<p dir="ltr">\[</p>
<p dir="ltr">\mathbf{z}=\boldsymbol{\mu}</p>
<p dir="ltr">\]</p>

<p dir="rtl">באופן זה, הממסר פועל בצורה דטרמיניסטית, כלומר, עבור אותו קלט מתקבל תמיד אותו פלט.</p>

<p dir="rtl">פונקציית ההפסד מורכבת משני איברים:</p>
<p dir="ltr">\[</p>
<p dir="ltr">\mathcal{L}_{\mathrm{VAE}}</p>
<p dir="ltr">=</p>
<p dir="ltr">\mathcal{L}_{\mathrm{MSE}}</p>
<p dir="ltr">+</p>
<p dir="ltr">\beta D_{\mathrm{KL}}</p>
<p dir="ltr">\]</p>

<p dir="rtl">האיבר הראשון מודד את שגיאת השחזור של הסימבול, ואילו האיבר השני מעודד את ההתפלגות במרחב הסמוי להיות קרובה להתפלגות הנורמלית הסטנדרטית.</p>

<p dir="rtl">במחקר נקבע הערך \(\beta=0.1\), במטרה להעניק משקל גבוה יותר לדיוק בשחזור הסימבול, ומשקל נמוך יותר לאילוץ ההתפלגות במרחב הסמוי.</p>
<p dir="rtl">אם ישאלו מדוע נבחר מודל גנרטיבי</p>
<p dir="rtl">המטרה הייתה לבחון האם למידת ייצוג הסתברותי של חלון הדגימות הרועשות יכולה לסייע בשחזור הסימבול המשודר, בהשוואה למיפוי ישיר כפי שמתבצע ברשת MLP.</p>

<p dir="rtl">בתצורת הבסיס (Canonical Setup), ביצועי ה-VAE היו קרובים לביצועי DF, בדומה ל-MLP. כלומר, המורכבות הנוספת של המודל הגנרטיבי לא תורגמה ליתרון משמעותי בתרחיש זה.</p>
<p dir="ltr">--</p>
<p dir="rtl">- Latent Representation: עדיף לומר שהרשת לומדת ייצוג סמוי הסתברותי של החלון הרועש, ולא שהיא לומדת את התפלגות החלון הרועש עצמו.</p>
<p dir="rtl">- Compact Representation: לא הייתי משתמש במונח &quot;ייצוג קומפקטי&quot;, מכיוון שהקלט כולל שבעה ממדים ואילו המרחב הסמוי כולל שמונה ממדים.</p>
<p dir="rtl">- Variance: כדאי לוודא האם ה-Encoder מפיק</p>

<p dir="ltr">ENGLISH – Variational Autoencoder</p>
<p dir="ltr">The VAE is the generative-model-based relay, with 1,777 trainable parameters and a seven-sample window. It processes the real and imaginary components of the received signal separately.</p>

<p dir="ltr">The encoder maps the noisy window, through two hidden layers of 32 and 16 units, to the parameters of an eight-dimensional latent distribution, represented by a mean vector and a vector describing the variances.</p>

<p dir="ltr">The decoder takes the latent representation and maps it, through two hidden layers of 16 and 32 units, to a single soft estimate of the transmitted symbol.</p>

<p dir="ltr">In other words, the network learns a latent representation of the noisy window and uses it to reconstruct the original transmitted symbol.</p>

<p dir="ltr">The equations shown on the slide are Equations 2.11, 2.12, and 2.14 from the thesis, describing the ELBO, the VAE loss function, and the reparameterization trick.</p>

<p dir="ltr">During training, the network samples the latent representation using the reparameterization trick. At inference, it uses the mean vector directly, making the relay deterministic.</p>

<p dir="ltr">The loss function consists of the MSE reconstruction error and a KL divergence term weighted by beta. Beta was set to 0.1 to place greater emphasis on accurate symbol reconstruction and less emphasis on regularizing the latent distribution.</p>
<p dir="ltr">If asked why a generative model was chosen</p>
<p dir="ltr">The objective was to investigate whether learning a probabilistic latent representation of the noisy window could improve symbol reconstruction compared with a direct mapping, such as the one used by the MLP.</p>

<p dir="ltr">In the canonical setup, the VAE performed close to DF, similarly to the MLP. Therefore, the additional complexity of the generative model did not translate into a significant performance advantage in this scenario.</p>

## 10. Transformer: attention over 11 samples, past and future

<p dir="rtl">### **Transformer – עברית**</p>

<p dir="rtl">ממסר ה-Transformer פועל על חלון של 11 דגימות, הכולל את הדגימה הנוכחית, חמש דגימות מהעבר וחמש מהעתיד. הרכיב הממשי והרכיב המדומה מעובדים בנפרד.</p>

<p dir="rtl">כל דגימה ממופה לווקטור בעל 32 ממדים, בתוספת Positional Encoding. לאחר מכן, הייצוג עובר דרך שתי שכבות Encoder, שכל אחת כוללת ארבעה ראשי Attention, רשת Feedforward ברוחב 64, חיבורי Residual ו-Layer Normalization.</p>

<p dir="rtl">הפלט המתאים לדגימה המרכזית עובר דרך שכבות בגודל 32, 16 ונוירון יציאה עם tanh. לפלט מתווספת הדגימה המקורית, כך שהרשת לומדת תיקון לדגימה הרועשת, ולא את הסימבול מאפס.</p>

<p dir="rtl">בסך הכול, הרשת כוללת 17,697 פרמטרים נלמדים.</p>

<p dir="rtl">מנגנון ה-Attention פועל ללא מסכה, ולכן, בניגוד לממסרי ה-Mamba שנבחנו, ה-Transformer יכול להשתמש גם בדגימות עתידיות.</p>

<p dir="rtl">**אם ישאלו על ביצועי ה-Transformer:**</p>

<p dir="rtl">בתצורת הבסיס, ביצועיו היו פחות טובים מאלו של הממסרים הפשוטים ברמות SNR נמוכות. גם בערוצים בעלי זיכרון, תחת תקציב פרמטרים דומה, הוא לא השיג ביצועים טובים יותר מה-MLP.</p>

<p dir="ltr">### **Transformer – English**</p>

<p dir="ltr">The Transformer operates on an eleven-sample window, including the current sample, five past samples, and five future samples. The real and imaginary components are processed separately.</p>

<p dir="ltr">Each sample is projected into a 32-dimensional vector with positional encoding. Two encoder layers follow, each with four-head self-attention, a feedforward network of width 64, residual connections, and layer normalization.</p>

<p dir="ltr">The centre representation passes through layers of 32 and 16 units, followed by a single tanh output. The original centre sample is added back, so the network learns a correction to the noisy sample rather than estimating the symbol from scratch.</p>

<p dir="ltr">The network contains 17,697 trainable parameters.</p>

<p dir="ltr">Attention is unmasked, allowing the Transformer to use future samples, unlike the evaluated Mamba relays.</p>

<p dir="ltr">**If asked about the Transformer’s performance:**</p>

<p dir="ltr">In the canonical setup, it underperformed the simpler relays at low SNR. On channels with memory, under similar parameter budgets, it did not outperform the MLP either.</p>

<p dir="rtl">כדאי לשמור את ההסבר על השהיית ההחלטה של חמישה סימבולים להשוואת המורכבות החישובית בהמשך.</p>

## 11. Simplified Mamba-S6: a causal scan that sees 6 of 11 samples

<p dir="rtl">### **Mamba – עברית**</p>

<p dir="rtl">ממסר ה-Mamba מבוסס על מודל מרחב מצבים (State-Space Model). הרשת מעבדת את הדגימות לפי סדרן ושומרת וקטור מצב פנימי בעל 16 ממדים, שמתעדכן בכל דגימה. עדכון המצב תלוי בקלט, ומכאן המונח Selective.</p>

<p dir="rtl">הרשת כוללת שני בלוקים, שכל אחד מהם כולל Layer Normalization, הרחבת הייצוג מ-32 ל-64 ממדים עם פונקציית אקטיבציה SiLU, מנגנון Selective Scan ומיפוי חזרה ל-32 ממדים עם Residual Connection.</p>

<p dir="rtl">משוואות ה-Selective Scan המוצגות בשקף מבוססות על המימוש בקוד. הן מתארות דיסקרטיזציה התלויה בקלט, עדכון רקורסיבי של המצב ומיפוי ליניארי של המצב לפלט, בתוספת Skip Connection.</p>

<p dir="rtl">הסריקה מתבצעת בכיוון אחד בלבד, והפלט נלקח מהמיקום המרכזי בחלון. לכן, הרשת משתמשת רק בשש מתוך 11 הדגימות — הדגימה הנוכחית וחמש דגימות מהעבר, ללא דגימות עתידיות.</p>

<p dir="rtl">מדובר בגרסה מפושטת של Mamba, ללא Depthwise Convolution וללא מנגנון Gating. בסך הכול, הרשת כוללת 24,001 פרמטרים, כולל הפרמטרים של מיפוי \\(C\\), שאינו בשימוש בפועל.</p>

<p dir="rtl">**אם ישאלו כיצד מתקבל הפלט:**</p>

<p dir="rtl">מנגנון הפלט וה-Skip Connection זהים לאלו של ה-Transformer. הרשת לומדת תיקון לדגימה הרועשת ולא את הסימבול מאפס.</p>

<p dir="ltr">### **Mamba – English**</p>

<p dir="ltr">The Mamba relay is based on a state-space model. It processes the samples sequentially and maintains a 16-dimensional internal state that is updated at each sample. The state transitions are input-dependent, which is what makes the model selective.</p>

<p dir="ltr">The network consists of two blocks, each containing layer normalization, an expansion from 32 to 64 dimensions with SiLU activation, a selective scan, and a projection back to 32 dimensions with a residual connection.</p>

<p dir="ltr">The selective scan equations shown on the slide follow the actual code implementation. They describe input-dependent discretization, recursive state updates, and a linear mapping from the state to the output, together with a skip connection.</p>

<p dir="ltr">The scan is causal, and the output is taken from the centre of the window. Therefore, the network uses only six of the eleven samples: the current sample and five past samples, without using future samples.</p>

<p dir="ltr">This is a simplified version of Mamba, without depthwise convolution or gating. It contains 24,001 parameters, including the unused C projection.</p>

<p dir="ltr">**If asked how the output is obtained:**</p>

<p dir="ltr">The readout and skip connection are identical to those of the Transformer. The network learns a correction to the noisy sample rather than estimating the transmitted symbol from scratch.</p>

<p dir="rtl">**נקודה חשובה להגנה:** כדאי להדגיש שמדובר במימוש מפושט של Mamba ולא בארכיטקטורה המקורית המלאה. בנוסף, בהשוואה ל-Transformer, העיבוד הסיבתי אינו דורש המתנה לדגימות עתידיות, ולכן אינו מוסיף השהיית החלטה הנובעת מהמתנה כזו.</p>

## 12. Simplified Mamba-2 SSD: the same scan, in gated chunks

<p dir="rtl">Mamba-2 מחליף את ה־scan הסדרתי ב־scan שעובד בחלקים. בתוך כל חלק של שמונה דגימות הוא מפעיל kernel סיבתי, משולש תחתון, ואת ה־state הוא מעביר מחלק לחלק. זו המשוואה הראשונה בכרטיס: המטריצה M מתאפסת מעל האלכסון, ולכן כל יציאה תלויה רק בדגימה הנוכחית ובדגימות שלפניה.</p>
<p dir="rtl">בכל בלוק יש שני ענפים: שכבת ה־SSD על expansion עם SiLU, ו־gate עם sigmoid. המכפלה שלהם עוברת projection חזרה ל־32, ומתווספת ל־residual. גם כאן המשוואות הן כפי שהן ממומשות בקוד.</p>
<p dir="rtl">כמו Mamba-S6, גם הוא נקרא במרכז החלון, ומשתמש בשש מתוך 11 הדגימות. עם 26,179 פרמטרים, הוא הממסר הגדול ביותר.</p>
<p dir="rtl">גם הוא מפושט: אין depthwise convolution, וה־gate הוא sigmoid במקום ה־SiLU המנורמל של המקור. הפרמטרים A מאותחלים ללוג של 1 עד 16, ויש gradient clipping בנורמה 1.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Mamba-2 replaces the sequential scan with a chunked one. Inside each chunk of eight samples it applies a causal, lower-triangular kernel, and it carries the state from one chunk to the next.</p>
<p dir="ltr">Each block has two branches, the SSD layer on a SiLU expansion and a sigmoid gate. Their product is projected back to 32 and added to the residual.</p>
<p dir="ltr">Like Mamba-S6, it is read at the centre, so it uses six of the eleven samples. At 26,179 parameters, it is the largest relay.</p>
<p dir="ltr">It is simplified too: there is no depthwise convolution, and a sigmoid gate replaces the normalized SiLU gate. The A parameters start at the log of one through sixteen, and gradients are clipped at norm one.</p>
<p dir="ltr">If asked: in the reruns its seed spread on the ISI channel fell from above 3.28 dB to 0.97 dB, and no conclusion changed.</p>

## 13. Training settings of every learned relay, as run

<p dir="rtl">הטבלה הזו היא טבלה 4.2 בעבודה, והיא מרכזת את הגדרות האימון של כל ממסר נלמד, בדיוק כמו שהורצו.</p>
<p dir="rtl">המשותף לכולם: 100 אפוקים על BPSK ברעש לבן, עם Adam ועם MSE, בלי scheduler. ל־VAE יש בנוסף איבר KL עם β של 0.1.</p>
<p dir="rtl">ההבדלים הם בעיקר בין שתי קבוצות. ה־MLP וההיברידי עובדים עם קצב למידה של 10 בחזקת מינוס 2 ו־batch של 32, ושומרים את האפוק האחרון. ה־VAE וה־sequence models עובדים עם 10 בחזקת מינוס 3 ו־batch של 64. ה־sequence models עושים hold out ל־15 אחוז מהחלונות, ושומרים את המשקולות מהאפוק האחרון שבו ה־loss השתפר על הטוב ביותר עד אז. רק Mamba-2 משתמש ב־gradient clipping.</p>
<p dir="rtl">וחשוב להבהיר: אלה ההגדרות כפי שהורצו, ולכן הטענות בעבודה הן על המודלים שמומשו, ולא על הארכיטקטורות באופן כללי.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">This table, Table 4.2 in the thesis, lists the training settings of every learned relay exactly as run.</p>
<p dir="ltr">All of them trained for 100 epochs on BPSK in white noise, using Adam and mean squared error; the VAE adds a KL term with beta of 0.1.</p>
<p dir="ltr">The MLP and the hybrid use a learning rate of ten to the minus two with batches of 32, and keep the final epoch. The VAE and the sequence models use ten to the minus three with batches of 64.</p>
<p dir="ltr">The sequence models hold out fifteen percent of their windows and keep the weights from the last epoch that improved on the best training loss. Only Mamba-2 clips its gradients.</p>
<p dir="ltr">If asked whether the settings were tuned per model: the thesis reports them as run. The training SNR grid was a design choice, with no single-SNR ablation.</p>

## 14. Data sets and training runs

<p dir="rtl">השקף הזה מראה על כמה נתונים אומן כל מודל, וכמה פעמים.</p>
<p dir="rtl">ה־MLP וההיברידי אומנו על 25,000 דגימות, וה־VAE וה־sequence models על 50,000, בחלוקה שווה בין רמות ה־SNR של האימון. רק ה־sequence models עושים hold out ל־15 אחוז, כלומר 7,495 חלונות, כדי לדווח על דיוק.</p>
<p dir="rtl">סט הבדיקה זהה לכל הממסרים: 11 נקודות SNR, ובכל אחת 10 trials של 10,000 ביטים. כלומר מיליון ומאה אלף ביטים לכל ממסר, עם אותם seeds לכולם, כך שאפשר להשוות ביניהם בזוגות.</p>
<p dir="rtl">בהשוואה הבסיסית כל רשת אומנה פעם אחת. אחר כך אימנתי כל אחת שוב עם אותו תקציב, ול־MLP הרצתי גם שני אימונים עם אותו seed, והתוצאות יצאו זהות.</p>
<p dir="rtl">במחקרים האחרים היו יותר הרצות: ב־size sweep שלושה seeds לכל אחת מ־148 התצורות, ובערוצים עם זיכרון שלושה לכל מודל ולכל ערוץ, 36 בסך הכול.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">This slide covers the training data, and how many times each model was trained.</p>
<p dir="ltr">The MLP and the hybrid trained on 25,000 samples, and the VAE and the sequence models on 50,000, split evenly across the training SNRs. Only the sequence models hold out fifteen percent, 7,495 windows, to report accuracy.</p>
<p dir="ltr">Every relay is tested on the same set: 11 SNR points, each with 10 trials of 10,000 bits, so 1.1 million bits per relay.</p>
<p dir="ltr">In the canonical comparison each network was trained once. I later retrained each one with the same budget, and for the MLP I also ran two training runs with the same seed, which gave identical results.</p>
<p dir="ltr">The other studies used more runs: three initializations for each of the 148 configurations in the size sweep, and three per model and channel on the channels with memory, 36 in all.</p>
<p dir="ltr">If asked why only one training run in the basic comparison: that is a stated limitation. The intervals there do not include retraining variance, which is why I added the reruns and the three-seed studies.</p>

## 15. What they were trained on, and how training went

<p dir="rtl">על מה הרשתות אומנו? על חלונות של דגימות רועשות מציר אחד: BPSK ברעש לבן, בלי fading, ב־5, 10 ו־15 dB. המטרה היא הסימבול שנשלח במרכז החלון, פלוס או מינוס 1. אחר כך הן הופעלו בלי שינוי על QPSK עם Rayleigh fading, על כל ציר בנפרד.</p>
<p dir="rtl">לממסרים של ההשוואה הבסיסית, ה־loss לאורך האימון והמודלים המקוריים לא נשמרו בארכיון. לכן אני שופט אותם רק לפי ה־BER על סט הבדיקה, ולא נמדד אצלם פער בין אימון לבדיקה.</p>
<p dir="rtl">רישומי אימון יש מהמחקר של התקציב השווה: שמונה seeds של Transformer וארבעה של Mamba-S6. השגיאה על ה־held-out windows היא בערך בין 0.1 ל־0.3 אחוז בכולם, כלומר דיוק של 99.7 עד 99.9 אחוז.</p>
<p dir="rtl">והנקודה החשובה בשקף: seed אחד של ה־Transformer סיים עם loss גבוה פי 12 בערך מהאחרים, אבל עם כמעט אותו דיוק. הכישלון שלו מופיע רק כשה־SNR עולה. מכאן מגיעה המסקנה שהדיוק באימון לבדו לא מספיק כדי לזהות ריצה שנכשלה.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">What were the networks trained on? Windows of noisy samples from one axis: BPSK in white noise, without fading, at 5, 10 and 15 dB, with the transmitted centre symbol, plus or minus one, as the target. They were then applied unchanged to QPSK with Rayleigh fading.</p>
<p dir="ltr">For the canonical relays, the per-epoch losses and the original trained models were not archived, so they are judged on test bit error rate alone.</p>
<p dir="ltr">Training records do exist for the equal-budget study: eight Transformer initializations and four of Mamba-S6. Held-out error is between about 0.1 and 0.3 percent for all of them, an accuracy of 99.7 to 99.9 percent.</p>
<p dir="ltr">The key point is one Transformer run that ended with roughly twelve times the training loss of the others, at almost the same accuracy. It fails only at high SNR. So training accuracy alone cannot flag a failed run.</p>
<p dir="ltr">If asked whether training loss predicts the penalty: three of these penalties are lower bounds, so a correlation that treats them as exact is not supported, and the thesis does not claim one.</p>

## 16. Five hypotheses, stated before the results

<p dir="rtl">לפני שהרצתי את הניסויים, ניסחתי חמש השערות, והן מופיעות כאן כמו שנוסחו בעבודה.</p>
<p dir="rtl">הראשונה: ב־SNR נמוך, בין 0 ל־4 dB, חלק מהממסרים הנלמדים ישיגו BER נמוך יותר מ־AF. השנייה: מ־6 dB ומעלה, ל־DF יהיה ה־BER הנמוך ביותר, והוא יעקוף את כל הממסרים הנלמדים.</p>
<p dir="rtl">השלישית: ל־BER יש מינימום בגודל מודל כלשהו, כך שמודל גדול מדי יהיה בסוף גרוע יותר. הרביעית: כשלכל המודלים יש אותו תקציב, בערך 3,000 פרמטרים, ההבדלים בין הארכיטקטורות ייעשו זניחים.</p>
<p dir="rtl">והחמישית, המרכזית: איפה שממסר בלי זיכרון נכשל, בגלל זיכרון בערוץ או עיוות מוטה, MLP קטן עם חלון ימתן את הפגיעה, בלי ידע על הערוץ בכל בלוק.</p>
<p dir="rtl">אגיד כבר עכשיו שהנתונים לא תמכו בשתיים מהן. ולגבי החמישית: מול AF ו־DF היא נכונה כמעט מעצם בחירת הערוץ, ולכן המבחן המשמעותי שלה הוא מול גלאים שמכירים את מודל הערוץ.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Before running the experiments, I stated five hypotheses.</p>
<p dir="ltr">One: some learned relays beat AF at low SNR.</p>
<p dir="ltr">Two: from 6 dB up, DF has the lowest error rate.</p>
<p dir="ltr">Three: the error rate has a minimum at some intermediate model size, so a bigger model eventually does worse.</p>
<p dir="ltr">Four: at an equal budget of about 3,000 parameters, the differences between architectures become negligible.</p>
<p dir="ltr">And five, the central one: where memoryless relays fail, because of memory or biased distortion, a small windowed MLP mitigates the problem without per-block channel knowledge.</p>
<p dir="ltr">Two of these did not hold, and I&#x27;ll say so when we get there. As for the fifth: against AF and DF it holds almost by the choice of channel, so the real test is the comparison with model-based detectors.</p>

## 17. The canonical comparison

<p dir="rtl">נתחיל בהשוואה הבסיסית. השאלה כאן היא אם ממסרים נלמדים מנצחים את AF ואת DF, כשהערוץ בלי זיכרון והמקלטים מכירים אותו. הכול קבוע חוץ מהממסר, וזה הניסוי היחיד בעבודה שמבוקר עד הסוף. הוא בודק את השערות 1 עד 4.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Let&#x27;s begin with the canonical comparison. Everything is fixed except the relay, which makes this the only fully controlled experiment in the thesis.</p>

## 18. Learned relays track DF; they beat only the weak AF

<p dir="rtl">זו התוצאה של ההשוואה הבסיסית.</p>
<p dir="rtl">מה שרואים כאן הוא שהממסרים הנלמדים הפשוטים, ה־MLP, ההיברידי וה־VAE, צמודים ל־DF. הם נשארים בטווח של 0.004 ממנו ב־BER, ובמבחנים המזווגים אף אחד מהם לא יוצא טוב ממנו. כדי להבין למה זה קורה: לכל ציר, הסימן של ה־posterior mean זהה להחלטת ה־MAP, ולכן רשת שלמדה היטב סף רך מקבלת בממסר את אותן החלטות כמו DF, ונבדלת רק בעוצמות שהיא מעבירה. זו פרשנות סבירה, ולא מנגנון שבודד בניסוי.</p>
<p dir="rtl">בדיקת שפיות: ה־DF שמדדתי תואם את הנוסחה הסגורה לשני הופים, בסטייה של עד 3.6 אחוז. כך אני יודע שהסימולטור מכויל.</p>
<p dir="rtl">הנתונים תמכו בהשערה 1, אבל חשוב להסתכל על גודל האפקט. ה־AF שמימשתי חלש, כי תחת fading לדגימה אחרי החלוקה יש הספק ממוצע אינסופי. מול AF רגיל, היתרון של ה־MLP ב־0 dB הוא רק 0.3 עד 0.7 נקודות אחוז.</p>
<p dir="rtl">ומ־6 dB ומעלה, DF טוב לפחות כמו כל ממסר נלמד, עם אפס פרמטרים. אין כאן שום דבר שייחודי ללמידה.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Here is the canonical result.</p>
<p dir="ltr">The simple learned relays, the MLP, the hybrid and the VAE, track DF closely. They stay within half a percentage point of it, and paired tests never show any of them to be better.</p>
<p dir="ltr">As a sanity check, the measured DF matches its closed-form two-hop expression within 3.6 percent, which tells me the simulator is calibrated.</p>
<p dir="ltr">Hypothesis 1 holds, but the size of the win needs context. The AF I implemented is weak, because under fading the zero-forced sample has infinite mean power. Against a conventional AF, the MLP&#x27;s margin at 0 dB is only 0.3 to 0.7 percentage points.</p>
<p dir="ltr">And from 6 dB up, DF matches or beats every learned relay with zero parameters. Nothing here is unique to learning; the networks essentially reproduce what DF does.</p>

## 19. Window length matters more than model size

<p dir="rtl">האם מודל גדול יותר עוזר, או מזיק? הנתונים לא תמכו בהשערה 3: לא מצאתי עלייה עקבית ב־BER כשהמודל גדל. ומכיוון שלא מדדתי פער בין אימון לבדיקה, אני לא טוען ל־overfitting.</p>
<p dir="rtl">אז מה כן משפיע? החלון, וזה מה שהגרף מראה. בערוץ בלי זיכרון, חלון רחב לא מוסיף כלום, כי הדגימות השכנות לא אומרות דבר על הסימבול הנוכחי. בערוצים עם ISI של שלושה מקדמים, מעבר מחלון של דגימה אחת לחלון של שבע משפר ביותר מ־8 dB, כי החלון צריך לכסות את הזיכרון של הערוץ. ומודלים קטנים מאוד הספיקו: 4 פרמטרים בשלושה מהערוצים בלי זיכרון, ו־73 עד 145 בערוצים עם ISI.</p>
<p dir="rtl">גם להשערה 4 הנתונים לא תמכו לאורך כל תחום ה־SNR. בכ־3,000 פרמטרים, הפיזור היחסי בין המודלים יורד מ־17.4 אחוז ב־0 dB ל־4.1 אחוז ב־20 dB. אבל ב־SNR גבוה הפיזור הזה קטן מההבדל בין שני אימונים של אותו Transformer, ולכן אני לא יכול לומר שההבדלים אמיתיים, וגם לא שהם נעלמו.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Does a bigger model help or hurt? Hypothesis 3 is not supported: I found no robust rise in error as capacity grows. And since I did not measure a train/test gap, I make no claim about overfitting.</p>
<p dir="ltr">What does matter is the window, and that is what this figure shows. On memoryless channels a wider window adds nothing, because the neighbouring samples carry no information about the current symbol. On three-tap channels, widening the window from one sample to seven gains more than 8 dB, because the window has to cover the echo. Very small models were enough: 4 parameters on the memoryless channels, and 73 to 145 on the three-tap ones.</p>
<p dir="ltr">Hypothesis 4 does not hold across SNR either. At about 3,000 parameters, the relative spread between models falls from 17.4 percent at 0 dB to 4.1 percent at 20 dB. But at high SNR that spread is smaller than the run-to-run variation of a single Transformer, so I can&#x27;t say the differences are real, or that they vanish.</p>
<p dir="ltr">If asked whether the drop to 4.1% shows that size is the cause: no. Width, depth, state size, the context actually used and the optimizer settings also differ between the models.</p>

## 20. Channels with memory and limited information

<p dir="rtl">ועכשיו לחלק המרכזי של העבודה. כאן לערוץ יש זיכרון, עיוות לא לינארי, או מקדמים שהממסר לא מכיר. הנקודה החשובה היא שההשוואה שקובעת כאן היא לא מול AF ו־DF, אלא מול גלאים קלאסיים שמכירים את מודל הערוץ. זו השערה 5, והתרומה המרכזית של העבודה.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Now the main part. The channel has memory, nonlinear distortion, or coefficients the relay is not told. The comparison that matters here is not against AF and DF, but against classical detectors that know the channel model.</p>

## 21. A window removes the floor; MLSE stays ahead

<p dir="rtl">זה ערוץ עם ISI, כלומר ערוץ עם זיכרון: מסנן קבוע של שלושה מקדמים, שכל סימבול עובר דרכו.</p>
<p dir="rtl">כדי להבין למה AF ו־DF נכשלים כאן, נסתכל על המקדמים. המקדמים המפריעים ביחד, 0.910, חזקים יותר מהמקדם של הסימבול הנוכחי, 0.758. לכן כששני הסימבולים המפריעים הפוכים בסימן לסימבול הנוכחי, ההחלטה מתהפכת גם בלי רעש. זו תבנית סימנים אחת מתוך ארבע, ומכאן ה־error floor המדויק של 25 אחוז, של AF ושל DF עם סף אפס.</p>
<p dir="rtl">MLP של 170 פרמטרים יורד מתחת לרצפת השגיאות הזאת. ב־8 dB הוא מגיע ל־0.0065, ואימתתי אותו עד 1.2 כפול 10 בחזקת מינוס 7, ב־16 dB.</p>
<p dir="rtl">אבל Viterbi שמכיר את מודל הערוץ נשאר לפניו, והפער גדל ככל שהיעד מחמיר: 0.26 dB ביעד של שגיאה אחת לעשרה ביטים, ועד 2.53 dB ביעד של שגיאה אחת לעשרת אלפים.</p>
<p dir="rtl">שתי הסתייגויות. ה־MLP אומן בדיוק על המסנן הזה. ו־scalar MAP rule בלי חלון גם הוא יורד מתחת לרצפת השגיאות, אבל נשאר רחוק מאחור. מה שעושה את העבודה הוא החלון.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">This channel has a fixed three-tap echo. The interfering taps together outweigh the current symbol, so AF and zero-threshold DF hit an exact error floor of 25 percent: one sign pattern in four flips the decision.</p>
<p dir="ltr">A 170-parameter MLP removes the floor. It reaches 0.0065 at 8 dB, and I validated it down to 1.2 times ten to the minus seven at 16 dB.</p>
<p dir="ltr">But Viterbi with the true taps stays ahead, and the gap grows as the target tightens: 0.26 dB at one error in ten bits, up to 2.53 dB at one in ten thousand.</p>
<p dir="ltr">Two caveats. The MLP was trained on exactly this filter. And a scalar MAP rule, with no window, also breaks the floor but stays far behind. What does the work is the window.</p>

## 22. Linear MMSE trails; sequence models do not help

<p dir="rtl">בדקתי את הממסר גם מול קווי בסיס קלאסיים חזקים יותר.</p>
<p dir="rtl">משמאל: linear MMSE equalizer עם עד 11 מקדמים, שמקבל את הערוץ המדויק. הממסר הנלמד עדיין עוקף אותו, ב־1.8 עד 2.3 dB. המספר הזה לקוח מהריצה הטובה מתוך שלוש, ולכן הוא מעט אופטימי. בריצה החציונית היתרון הוא 1.4 עד 2.3 dB.</p>
<p dir="rtl">מימין, לכל המודלים יש אותו תקציב, בערך 3,000 פרמטרים, וה־MLP יוצא הטוב ביותר בכל שלושת הערוצים. הסדר בין שלושת ה־sequence models לא הוכרע, וממסרי ה־Mamba המפושטים רואים רק שש מתוך 11 הדגימות. לכן אני לא מסיק מכאן שהארכיטקטורה אינה חשובה. אני אומר רק שבמסגרת המודלים שבדקתי, אף sequence model לא עקף את ה־MLP.</p>
<p dir="rtl">מכאן מגיעה המסקנה: בערוצי ISI הסדר הוא MLSE מותאם ראשון, אחריו הממסר הנלמד, ואחריו ה־linear MMSE equalizer הטוב ביותר.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">I also tested stronger classical baselines.</p>
<p dir="ltr">On the left is a linear MMSE equalizer with up to eleven taps that is given the exact channel. The learned relay still beats it, by 1.8 to 2.3 dB. That uses the best of three runs, so it is slightly optimistic; with the median run the lead is 1.4 to 2.3 dB.</p>
<p dir="ltr">On the right, all models have the same budget of about 3,000 parameters, and the MLP comes out best on all three channels. I&#x27;m not claiming that architecture doesn&#x27;t matter, only that none of the sequence models I tested beat the MLP.</p>
<p dir="ltr">So on the ISI channels the order is: matched MLSE first, then the learned relay, then the best linear MMSE equalizer.</p>

## 23. The ordering reverses only when pilots run out

<p dir="rtl">כאן המקלט הקלאסי כבר לא מקבל את הערוץ. הוא צריך לשערך אותו מפיילוטים, כלומר מסימבולים שידועים מראש, וה־MLP לא משתמש בפיילוטים בכלל.</p>
<p dir="rtl">מה שרואים בגרף הוא ה־BER של המטען ב־10 dB, כתלות במספר הפיילוטים בכל בלוק. כשיש 20 פיילוטים או יותר, שערוך least squares ואחריו Viterbi עוקפים את ה־MLP. ב־10 פיילוטים לא התקבלה הכרעה ברורה, וב־5 פיילוטים ה־BER של המקלט הקלאסי עולה ל־0.1235, וה־MLP כבר מקדים. העבודה לא מפרידה בין שונות השערוך לבין אי־התאמה של המודל כסיבה לכך.</p>
<p dir="rtl">ובלי פיילוטים בכלל, ה־MLP עוקף את CMA, שהוא blind equalizer, מ־0 עד 12 dB. מ־14 dB ומעלה לא התקבלה הכרעה מובהקת.</p>
<p dir="rtl">ויש שלוש הסתייגויות שאני מעלה בעצמי. זה SNR אחד ו־estimator אחד. המקלט מניח מודל לינארי, והערוץ לא לינארי. וה־MLP מביא איתו מהאימון ידע על משפחת הערוצים.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Here the classical receiver has to estimate the channel from pilots, symbols known in advance.</p>
<p dir="ltr">At 10 dB, with 20 or more pilots per block, least-squares estimation followed by Viterbi beats the MLP. At 10 pilots the difference is not resolved, and at 5 pilots the MLP is ahead.</p>
<p dir="ltr">With no pilots at all, the MLP beats CMA, a blind equalizer, from 0 to 12 dB. From 14 dB up the difference is not resolved.</p>
<p dir="ltr">There are three caveats I&#x27;d raise myself. This is one SNR and one estimator. The receiver assumes a linear model, while the channel is nonlinear. And the MLP brings knowledge of the channel family from its training.</p>

## 24. Cost and coding

<p dir="rtl">עכשיו שני מחקרים משלימים. הראשון שואל כמה כל גישה עולה, בחישוב ובעיכוב. השני שואל מה משתנה כשיש קוד לתיקון שגיאות, וכשהממסר מפענח אותו. שניהם שייכים ליעד המחקר השני: אותה שאלה, תחת מגבלות של עיכוב ושל חישוב.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Next, two supplementary studies: what each approach costs in arithmetic and delay, and what changes when there is an error-correcting code.</p>

## 25. Done efficiently, MLSE is cheaper up to six taps

<p dir="rtl">נתחיל בחישוב. הממסר כאן עולה 208 הכפלות לכל סימבול.</p>
<p dir="rtl">Viterbi, כשמפרקים אותו נכון ל־in-phase ול־quadrature, צריך 16 הכפלות בשלושה מקדמים, 64 בחמישה, ו־256 בשבעה. כדי להבין את הצורה הזו: העלות של ה־trellis המפורק גדלה פי שניים עם כל מקדם נוסף, ואילו העלות של הממסר קבועה. לכן עד שישה מקדמים Viterbi זול יותר, ונקודת ה־crossover היא 6.70. את הפירוק בדקתי על 264 אלף סימבולים.</p>
<p dir="rtl">גם בעיכוב התמונה דומה: Viterbi עם עיכוב החלטה של שני סימבולים מדויק יותר מממסרי ה־MLP עם החלון, גם מאלה שמחכים חמישה או עשרה סימבולים.</p>
<p dir="rtl">והנקודה החשובה: אלה ספירות אנליטיות, לא מדידות של זמן ריצה או של חומרה, ולכן לא הראיתי לממסר יתרון ב־latency.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">The relay here costs 208 multiplications per symbol.</p>
<p dir="ltr">Viterbi, factorized properly into its in-phase and quadrature parts, needs 16 multiplications at three taps and 256 at seven. So it is cheaper up to six taps, with the crossover at 6.70. I verified the factorization on 264 thousand symbols.</p>
<p dir="ltr">Delay tells the same story: Viterbi with a decision delay of two symbols is more accurate than the windowed MLPs, even those that wait five or ten symbols.</p>
<p dir="ltr">These are analytical counts, not runtime or hardware measurements.</p>

## 26. With matched metrics, decoding at the relay wins

<p dir="rtl">במחקר עם הקוד יש תיקון שחשוב לי להציג בעצמי.</p>
<p dir="rtl">המפענח המקורי ביעד לא שקלל את הסימבולים לפי ה־reliability שלהם, ותחת המטריקה הזו הממסר הנלמד נראה טוב יותר. כדי להבין למה זה משנה: אחרי החלוקה במקדם הערוץ, הרעש בכל סימבול שונה, וסימבול שעבר deep fade רועש הרבה יותר. matched decoder נותן לו משקל קטן יותר, לפי הספק הערוץ.</p>
<p dir="rtl">עם matched decoder התמונה מתהפכת: פענוח בממסר מנצח את שתי גרסאות ה־MLP בכל trial ובכל SNR. ב־20 dB זה 3 שגיאות ביט מול 2,667, מתוך שלושה מיליון ביטים.</p>
<p dir="rtl">שתי הסתייגויות. הרצתי מחדש רק את שתי גרסאות ה־MLP, ולא את ממסר ה־Mamba המקודד. וההשוואה גם לא לגמרי שוויונית: ה־matched decoder מקבל את ה־channel magnitude, והממסרים הנלמדים אף פעם לא רואים אותו.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">In the coded study there is a correction I want to show you.</p>
<p dir="ltr">The original destination decoder did not weight symbols by their reliability, and under that metric the learned relay looked better. With matched metrics that do use the reliability, the picture reverses: decoding at the relay wins in every trial at every SNR. At 20 dB, that is 3 bit errors against 2,667.</p>
<p dir="ltr">Two qualifications. I reran only the two MLP read-outs, not the coded Mamba relay. And the comparison is not entirely even: the matched decoder gets the channel magnitude, which the learned relays never see.</p>

## 27. Conclusions

<p dir="rtl">ולסיום, שלושה דברים: איך יצאו ההשערות, מה בדיוק התרומה, ואיפה הגבולות של מה שהראיות מכסות.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Finally: how the hypotheses came out, what exactly the contribution is, and where the limits are.</p>

## 28. Two supported, two not, one supported within scope

<p dir="rtl">כך יצאו ההשערות, לפי הסיכום בטבלה 8.1.</p>
<p dir="rtl">הנתונים תמכו בהשערה 1: הממסרים הנלמדים עוקפים את ה־AF שמימשתי בין 0 ל־4 dB. אבל מול AF רגיל היתרון הוא רק 0.003 עד 0.007, והממסרים מסוג feedforward צמודים ל־DF.</p>
<p dir="rtl">השערה 2 נתמכה במובן של שוויון: מ־6 dB ומעלה DF משתווה לכל ממסר נלמד או עוקף אותו, עם אפס פרמטרים, ואף רשת לא הצליחה לעקוף אותו באופן שאפשר לזהות.</p>
<p dir="rtl">הנתונים לא תמכו בהשערות 3 ו־4, והשארתי אותן בדיוק כמו שניסחתי אותן מראש. בהשערה 3 לא נמצאה עלייה עקבית ב־BER עם הגודל. בהשערה 4 ההבדלים ב־SNR נמוך נשארים, וההתכנסות ב־SNR גבוה היא בתוך הרעש שבין seeds.</p>
<p dir="rtl">והנתונים תמכו בהשערה 5 במסגרת התרחישים שנבדקו. אני מבסס אותה על ההשוואה לגלאים שמכירים את מודל הערוץ, ולא על AF ו־DF.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Here is how the hypotheses came out, as summarized in Table 8.1.</p>
<p dir="ltr">Hypothesis 1 holds, but the margin over a conventional AF is small. Hypothesis 2 holds as parity: no learned relay beat DF. Hypotheses 3 and 4 are not supported, and I have kept them exactly as I stated them beforehand.</p>
<p dir="ltr">Hypothesis 5 holds within the configurations I tested, and I rest it on the comparison with model-based detectors, not on AF and DF.</p>

## 29. What these results say about keeping the trellis

<p dir="rtl">מה התוצאות האלה אומרות על הרעיון לשמור את ה־trellis? השקף בוחן אותן משלוש זוויות: ערוץ ידוע, ערוץ שמשוערך מפיילוטים, וחישוב.</p>
<p dir="rtl">כשהערוץ ידוע, Viterbi נשאר לפני ה־MLP עם החלון: ב־0.26 dB ביעד של שגיאה אחת לעשרה ביטים, וב־2.53 dB ביעד של אחת לעשרת אלפים. כשהמודל נכון, ה־trellis מנצח.</p>
<p dir="rtl">כשהערוץ משוערך מפיילוטים, least squares עם Viterbi מנצח מ־20 פיילוטים ומעלה, וה־MLP מוביל ב־5. זה בדיוק תחום המידע החלקי ש־ViterbiNet מכוון אליו. ובחישוב, Viterbi מפורק זול יותר מהממסר עד שישה מקדמים.</p>
<p dir="rtl">המסקנה שאני לוקח מהתוצאות האלה היא שהן מתיישבות עם הרעיון לשמור את ה־recursion וללמוד מהנתונים את ה־likelihoods שבתוכה, אבל הן לא בודקות אותו. את ViterbiNet עצמו לא הרצתי. הניסוי המתבקש הבא הוא ViterbiNet בממסר, עם אותם תקציבי פיילוטים ועם אותו מידע על הערוץ.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">What do these results say about keeping the trellis?</p>
<p dir="ltr">With the channel known, Viterbi stays ahead of the windowed MLP: by 0.26 dB at one error in ten bits, and by 2.53 dB at one in ten thousand. When the model is right, the trellis wins.</p>
<p dir="ltr">With the channel estimated from pilots, least squares plus Viterbi wins from 20 pilots up, and the MLP leads at 5. That is exactly the limited-information regime ViterbiNet targets.</p>
<p dir="ltr">And in arithmetic, factorized Viterbi is cheaper than the relay up to six taps.</p>
<p dir="ltr">My reading is that this is consistent with keeping the recursion and learning its likelihoods from data, but my results do not test that. I did not run ViterbiNet itself. The natural next experiment is ViterbiNet at the relay, with the same pilot budgets and the same channel information.</p>
<p dir="ltr">If asked whether ViterbiNet would close the 5-pilot gap: I do not know; that is the experiment I would run first.</p>

## 30. Bounded comparisons, not a general boundary

<p dir="rtl">אז מה התרומה, בניסוח מדויק?</p>
<p dir="rtl">פרק 6 הוא אוסף של השוואות נפרדות, כל אחת בגבולות שלה, בין ממסרים נלמדים קטנים שאומנו על משפחה של פגיעות בערוץ, לבין גלאים מבוססי מודל שמקבלים כמויות שונות של מידע על הערוץ. כשהערוץ ידוע, MLSE מותאם מוביל, והפער גדל ככל שהיעד מחמיר. התמונה משתנה רק במצבים שבהם אין מספיק מידע על הערוץ: ב־5 פיילוטים ב־10 dB, ומול מימוש אחד של CMA עד 12 dB.</p>
<p dir="rtl">אני לא טוען שהתוצאות האלה מגדירות גבול כללי, וגם הרשת לא עובדת בלי ידע: היא מביאה איתה מהאימון את משפחת הערוצים.</p>
<p dir="rtl">העיקרון עצמו מוכר, בין השאר מ־ViterbiNet. מה שחדש הוא המדידה שלו בממסר עם שני הופים, מול גלאים קלאסיים מותאמים, עם מבחנים מזווגים, bounds והרצות חוזרות.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">So, stated precisely, what is the contribution?</p>
<p dir="ltr">Chapter 6 is a set of separate, bounded comparisons. With the channel known, matched Viterbi leads, and its lead grows as the target tightens. The ordering flips only when information runs short: at 5 pilots at 10 dB, and against one CMA implementation up to 12 dB.</p>
<p dir="ltr">I don&#x27;t claim a general boundary, and the network is not knowledge-free either: it brings the channel family with it from training.</p>
<p dir="ltr">The principle is already known, from ViterbiNet among others. What is new is measuring it in a two-hop relay, against matched classical detectors, with paired tests, bounds and reruns.</p>

## 31. What the evidence does not cover

<p dir="rtl">אלה הדברים שהראיות לא מכסות.</p>
<p dir="rtl">קודם המגבלות. ממסר אחד בלי קו ישיר, וזיכרון בערוץ רק עד שבעה מקדמים. הממסרים של ההשוואה הבסיסית אומנו על BPSK ולא קיבלו את ה־channel magnitude. המחקרים משתמשים בשלושה seeds, הטבלאות מראות את הטוב מתוך שלושה, והמבחנים בלי תיקון להשוואות מרובות. לא בדקתי DFE ולא reduced-state MLSE, ובמחקר עם הקוד המפענח קיבל מידע שהרשתות לא קיבלו.</p>
<p dir="rtl">ומה שלא נבדק. אימון דרך ההופ השני: הממסרים הנלמדים אומנו על ההופ הראשון בלבד, אבל נמדדו ביעד. יעד נלמד, או כזה שמתוכנן יחד עם הממסר. ViterbiNet בממסר, ו־estimate-and-forward כקו בסיס. ה־BER ביעד של ה־BCJR control, שנמדד רק במוצא הממסר. פער בין אימון לבדיקה, ולכן overfitting לא הוכח. ה־cGAN, שמימשתי אבל לא הערכתי. וגם לא הסתגלות תוך כדי פעולה, או משפחות ערוצים מחוץ לאימון.</p>
<p dir="rtl">אם אמשיך את המחקר, אתחיל בשני דברים: לתת לשני הצדדים בדיוק אותו מידע, ולבנות נקודת ייחוס אופטימלית לכל השרשרת. אחריהם, אימון דרך ההופ השני, ו־ViterbiNet בממסר.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Here is what the evidence does not cover.</p>
<p dir="ltr">First, the limitations. One relay with no direct link, and channel memory only up to seven taps. The canonical relays were trained on BPSK and never given the channel magnitude. The studies use three seeds, the tables report the best of three, and the tests are not corrected for multiple comparisons. I did not test decision-feedback or reduced-state Viterbi, and in the coded study the decoder received information the networks did not.</p>
<p dir="ltr">Second, what I did not test. Training through the second hop: the learned relays are trained on the first hop alone, but measured at the destination. A learned or jointly designed destination. ViterbiNet at the relay, or estimate-and-forward as a baseline. The destination error rate for the BCJR control, which is measured at the relay output only. A train/test gap, so overfitting is not established. The cGAN, which I implemented but did not evaluate. And online adaptation, or channel families outside training.</p>
<p dir="ltr">If I continued, I would start by giving both sides exactly the same information, and by building an optimal reference for the whole chain. After that would come training through the second hop, and ViterbiNet at the relay.</p>

## 32. close

<p dir="rtl">לסיכום, במשפט אחד: כשיש מודל נכון של הערוץ, הגילוי הקלאסי מנצח, והוא גם זול יותר. ממסר נלמד קטן עזר רק במצבים הספציפיים שבדקתי, שבהם חסר מידע על הערוץ.</p>
<p dir="rtl">זו התשובה לשאלה שפתחתי בה, בגבולות של הניסויים שהצגתי. התזה, הקוד והנתונים זמינים בקישורים שבשקף.</p>
<p dir="rtl">תודה רבה. אשמח לשאלות.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">To sum up in one sentence: when you have the right channel model, classical detection wins, and it costs less. A small learned relay helped only in the specific information-poor settings I tested.</p>
<p dir="ltr">Thank you. I&#x27;m happy to take your questions.</p>

## 33. Why the implemented AF is weak

<p dir="rtl">שקף הגיבוי הזה עונה על שאלה הוגנת: האם ניצחתי קו בסיס חלש מדי? התשובה היא שחלקית כן, וכתבתי את זה בעבודה.</p>
<p dir="rtl">ה־AF שמימשתי מחלק במקדם הערוץ, ואז מנרמל בלוק שלם. כדי להבין למה זה חלש: הספק הערוץ מתפלג אקספוננציאלית, ולכן התוחלת של אחד חלקי הספק הערוץ היא אינטגרל שמתבדר. ה־deep fades קובעים את ההגבר, וה־BER תלוי באורך הבלוק: בין 0.387 בבלוקים של 50 סימבולים, ל־0.413 בבלוקים של 50,000.</p>
<p dir="rtl">בגלל זה הוספתי AF רגיל. עם הגבר משתנה הוא מגיע ל־0.342 ב־0 dB, ועם הגבר קבוע ל־0.338. מולם, היתרון של ה־MLP הוא רק 0.3 עד 0.7 נקודות אחוז. היתרון של 0.3 נמצא ממש מחוץ לרווח הסמך של ה־Monte Carlo, ורווח הסמך הזה לא כולל את השונות בין אימונים.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">This backup slide answers a fair question: did I beat a baseline that was too weak? Partly, yes, and the thesis says so.</p>
<p dir="ltr">The implemented AF zero-forces and then normalizes a whole block. But the mean of one over the channel power is infinite, so the deepest fades set the gain, and the error rate depends on the block length, from 0.387 to 0.413.</p>
<p dir="ltr">That is why I added conventional AF. With variable gain it reaches 0.342 at 0 dB, and with fixed gain 0.338. Against these, the MLP&#x27;s margin is only 0.3 to 0.7 percentage points. The 0.3-point margin sits just outside the Monte Carlo interval, and that interval does not include the variation between training runs.</p>

## 34. The two-hop DF closed form

<p dir="rtl">שקף הגיבוי הזה גוזר את הנוסחה הסגורה של DF, שמשמשת לכיול הסימולטור. QPSK עם קוד Gray הוא בעצם שני ערוצי BPSK בלתי תלויים, ולכן אפשר לחשב לכל ביט בנפרד.</p>
<p dir="rtl">לביט אחד ב־Rayleigh fading, הסתברות השגיאה היא חצי, כפול 1 פחות שורש של גמא חלקי 1 ועוד גמא, כשגמא הוא ה־SNR לביט, כלומר חצי מ־Es/N0.</p>
<p dir="rtl">בשני הופים, ביט יוצא שגוי רק אם בדיוק הופ אחד הפך אותו, כי אם שני ההופים הופכים אותו, הוא חוזר להיות נכון. מזה מקבלים 2P כפול 1 פחות P.</p>
<p dir="rtl">זה 0.3333 ב־0 dB ו־0.0098 ב־20 dB, וה־DF שמדדתי מתאים לנוסחה בסטייה יחסית של עד 3.6 אחוז. זו בדיקת כיול לסימולטור, ולא הוכחה של כל תוצאה.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">This backup slide derives the DF closed form. Gray-coded QPSK is two independent BPSK channels.</p>
<p dir="ltr">For one bit under Rayleigh fading, the error probability is one half, times one minus the square root of gamma over one plus gamma, where gamma is the SNR per bit, half of Es/N0.</p>
<p dir="ltr">Over two hops, a bit is wrong only if exactly one hop flips it, which gives two P times one minus P.</p>
<p dir="ltr">That is 0.3333 at 0 dB and 0.0098 at 20 dB, and the measured DF matches within 3.6 percent.</p>

## 35. How uncertainty is reported

<p dir="rtl">השקף הזה מסביר איך דיווחתי על אי־הוודאות. כל נקודה בהשוואה הבסיסית היא 10 trials של 10,000 ביטים.</p>
<p dir="rtl">ההשוואות המזווגות הן מבחן Wilcoxon דו־צדדי על הפרשי מספרי השגיאות באותם trials, בלי תיקון להשוואות מרובות. והנקודה החשובה: אם לא דוחים, זה לא אומר ששתי השיטות שוות.</p>
<p dir="rtl">עם 10 זוגות, ה־p הקטן ביותר שאפשר לקבל הוא 2 חלקי 2 בחזקת 10, בערך 0.002. עם חמישה זוגות הוא 0.0625, ולכן חמישה זוגות לעולם לא יגיעו אל מתחת ל־0.05.</p>
<p dir="rtl">כשיש שלושה seeds אני משתמש ברווח סמך של t, עם מקדם 4.303, שהוא רחב בכוונה. וכשממסר לא מגיע ליעד, אני רושם lower bound, ולא מוחק את היעד. בעבר, כשיעדים כאלה נמחקו, ממסר Mamba חלש נראה טוב: ה־penalty שלו היה 4.69 dB, ואחרי התיקון הוא מעל 9.11.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Every point in the canonical comparison is 10 trials of 10,000 bits.</p>
<p dir="ltr">Paired comparisons use a two-sided Wilcoxon signed-rank test on the error counts, with no correction for multiple comparisons. Failing to reject does not mean that two methods are equal.</p>
<p dir="ltr">With ten pairs, the smallest attainable p-value is two over two to the tenth, about 0.002.</p>
<p dir="ltr">With three training seeds I use a t-interval, with a factor of 4.303. And when a relay misses a target, I report a lower bound rather than dropping the target. When such targets used to be dropped, a weak Mamba relay looked good: its penalty read 4.69 dB, and after the correction it is above 9.11.</p>

## 36. What reran exactly, and what moved

<p dir="rtl">האם אפשר לשחזר את טבלה 5.2? את העמודות הקלאסיות כן, ביט אחר ביט. את הנלמדות לא, כי המשקולות המקוריות ומצב מחולל המספרים האקראיים לא נשמרו.</p>
<p dir="rtl">לכן אימנתי מחדש עם אותם תקציבים, ואני מציג את זה כאימונים חדשים, ולא כשחזור.</p>
<p dir="rtl">חלק מהמספרים זזו. למשל, הפיזור בין ה־seeds של Mamba-2 בערוץ ה־QPSK עם ISI ירד מיותר מ־3.28 dB ל־0.97. הנקודה החשובה היא שאף מסקנה לא השתנתה, והסדר של הטוב מתוך שלושה נשמר בכל שלושת הערוצים. ועם אותו seed על אותה מכונה, שני אימוני MLP נתנו משקולות זהות ואת כל 110 ערכי ה־BER.</p>
<p dir="rtl">בנוסף, כל ערך בטבלאות נבדק מול הנתונים שנשמרו במאגר, ב־892 בדיקות, וכל ניסוי מקושר לסקריפט ול־commit שלו.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Can Table 5.2 be reproduced? The classical columns can, bit for bit. The learned ones cannot, because the original weights and random-number-generator states were not saved.</p>
<p dir="ltr">So I retrained with the same budgets, and I present these as new training runs, not as a replay.</p>
<p dir="ltr">Some numbers moved. For example, the Mamba-2 seed spread on the QPSK ISI channel went from above 3.28 dB to 0.97. But no conclusion changed, and with the same seed on the same machine the results are identical.</p>

## 37. Likely machine-learning questions, short answers

<p dir="rtl">שקף הגיבוי הזה מרכז שאלות שחוקר בתחום למידת המכונה עשוי לשאול, עם תשובה קצרה לכל אחת. כדאי להתכונן במיוחד לשלוש מהן.</p>
<p dir="rtl">שאלה 1: למה האימון היה על BPSK ברעש לבן, והבדיקה על QPSK עם Rayleigh fading? זו החלטת תכנון: denoiser אחד לכל ציר, שלא תלוי בערוץ. כל ציר נושא פלוס או מינוס 1 חלקי שורש 2, כלומר הזזה של 3 dB, ולא נעשה ablation של SNR אימון יחיד.</p>
<p dir="rtl">שאלה 4: האם ה־hyperparameters כוונו לכל מודל? הם מדווחים כמו שהורצו, בטבלה 4.2, והטענות הן על המודלים שמומשו, ולא על הארכיטקטורות באופן כללי.</p>
<p dir="rtl">שאלה 9: למה לא לתת לרשת את ה־channel magnitude? זה פער ידוע: ה־zero forcing משתמש במקדם הערוץ, הרשת לא, וה־matched decoder קיבל את הספק הערוץ של ההופ הראשון. הצעד הבא הוא מידע שווה לשני הצדדים.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">This backup slide collects likely machine-learning questions, each with a short answer. Questions 1, 4 and 9 are the ones to prepare best.</p>

## 38. Sources the slides rely on

<p dir="rtl">אלה המקורות שהשקפים נשענים עליהם, מחולקים לפי נושא, במספור של רשימת המקורות בעבודה, שיש בה 52 מקורות. מקור 24, ViterbiNet, הוא העבודה הקרובה ביותר, כפי שהצגתי בתחילת ההרצאה.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">These are the references the slides rely on, numbered as in the thesis bibliography, which has 52 entries.</p>
