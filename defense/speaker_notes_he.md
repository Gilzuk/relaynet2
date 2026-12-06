# טקסט לתרגול ההגנה (Speaker Notes)

זה הטקסט של ה־Speaker Notes כפי שהוא במצגת (Slides artifact, גרסה 212, 40 שקפים) וב־`RelayNet_Defense.pptx`, כולל העריכות שלך מהעורך. 
רשימת הבדיקה `speaker_notes_validation.md` מתייחסת לנוסח של גרסה 54.

בשקפים 7 ו־8 ה־Notes הגיעו למגבלת 4,000 התווים של המצגת, ולכן ייתכן שחלק מהטקסט שם נחתך. בשקף 23 המשפט האחרון, שנקטע באמצע מילה, הושלם בגרסה 211.

<!-- section: Problem, system, relays -->

## 1. Deep Learning Architectures for Two-Hop Relay Communication

<p dir="rtl">בוקר טוב לכולם, ותודה שבאתם. שמי גיל צוקרמן, ואני אציג את עבודת התזה שלי, שנעשתה בהנחיית ד״ר אנטולי חינה.</p>
<p dir="rtl">העבודה עוסקת בשאלה מעשית: מתי באמת שווה לשים רשת נוירונים קטנה בממסר, במקום שיטה קלאסית? ואיך התשובה תלויה במה שהממסר יודע על הערוץ, ובכמה חישוב הוא יכול להרשות לעצמו?</p>
<p dir="rtl">מבנה ההרצאה עוקב אחרי השאלה הזו. אתחיל בהשוואה מבוקרת על ערוץ בלי זיכרון, שבה הדבר היחיד שמשתנה הוא הממסר. משם אעבור לחלק המרכזי: ערוצים עם זיכרון, ומצבים שבהם יש רק מידע חלקי על הערוץ. אחר כך אדבר על עלות החישוב ועל קידוד, ואסיים במה שהעבודה מראה, ואיפה זה נגמר.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Good morning, everyone. My name is Gil Zukerman, and I&#x27;m presenting my M.Sc. thesis, supervised by Dr. Anatoly Khina.</p>
<p dir="ltr">The thesis asks a practical question: when does a small neural network at a relay actually beat the classical methods, and how does the answer depend on what the relay knows about the channel, and on how much computation it can afford?</p>
<p dir="ltr">I&#x27;ll start with a controlled comparison on a memoryless channel. Then comes the main part, channels with memory and limited channel information. After that I&#x27;ll look at cost and coding, and I&#x27;ll close with what the evidence supports and where it stops.</p>

## 2. question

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

## 3. Two hops, one half-duplex relay, no direct link

<p dir="rtl">המערכת כוללת מקור (Source), ממסר אחד (Relay) הפועל במצב Half-Duplex ויעד (Destination), ללא ערוץ תקשורת ישיר בין המקור ליעד. הממסר קולט בחריץ זמן אחד ומשדר בחריץ הזמן הבא.</p>

<p dir="rtl">הממסר מבצע שלושה שלבים: תחילה, הוא מפעיל אקוליזציה מסוג Zero-Forcing על האות המתקבל, באמצעות חלוקה במקדם הערוץ של ההופ הראשון. לאחר מכן, הוא מפעיל את פונקציית הממסר, שיכולה להיות AF, DF או ממסר נלמד. לבסוף, הוא מנרמל את ההספק של בלוק האות לפני השידור. גם היעד מבצע אקוליזציה מסוג Zero-Forcing ובוחר את הסימבול הקרוב ביותר.</p>

<p dir="rtl">בתצורת הבסיס (Canonical Setup), האות הוא QPSK עם קידוד Gray, ללא קידוד לתיקון שגיאות. ערוץ ה-Fading מתפלג Rayleigh, ומוגרל מחדש בכל סימבול בשני ההופים. שני ההופים פועלים באותו SNR. הפרמטר היחיד המשתנה בין הניסויים הוא פונקציית הממסר.</p>

<p dir="rtl">פרט נוסף שחשוב לזכור: הממסרים הנלמדים מעבדים בנפרד את הרכיבים In-Phase ו-Quadrature, אינם מקבלים מידע על משרעת הערוץ (Channel Magnitude), ואומנו על אותות BPSK בתנאי רעש לבן, ולא על ערוץ התקשורת הנבחן במחקר זה. כל אחד מהצירים מנורמל להספק יחידה (Unit Power), ורעש ההופ השני נקבע בהתאם להספק הנמדד, כך שכל הממסרים פועלים באותו SNR.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">The system has a source, one half-duplex relay and a destination, with no direct link. The relay listens in one time slot and transmits in the next.</p>
<p dir="ltr">The relay zero-forces what it receives, dividing by the first-hop channel, applies its relay function, and normalizes the block power before transmitting. The destination zero-forces as well and picks the nearest symbol.</p>
<p dir="ltr">In the canonical setup the signal is uncoded Gray-coded QPSK, Rayleigh fading is redrawn every symbol on both hops, and both hops have the same SNR. Only the relay function changes.</p>
<p dir="ltr">One detail to keep in mind: the learned relays process the in-phase and quadrature parts separately, never see the channel magnitude, and were trained on BPSK in white noise, not on this channel. Each axis is normalized to unit power, and the second-hop noise is set from the measured power, so every relay operates at the same SNR.</p>

## 4. From zero parameters to 26,179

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
<p dir="rtl">בניסוי הקידוד לא נעשה שימוש בממסרים שאומנו באמצעות MSE. לתרחיש המקודד אומנו ממסרים נפרדים כמסווגים בין ארבעת סימבולי ה-QPSK, עם יציאת Softmax ופונקציית הפסד Cross-Entropy. העיקרי שבהם הוא MLP בעל 756 פרמטרים (42→16→4), שאומן על מסגרות מקודדות ב-5, 10 ו-15 dB, וממנו נגזרו גרסאות הפלט הקשיח והרך. גם ממסר ה-Mamba המקודד, שנבדק רק בהשוואה הלא-משוקללת, הוא מסווג בעל ארבע מחלקות שאומן עם Cross-Entropy.</p>

<p dir="rtl">כלומר, העבודה משתמשת בשתי פונקציות ההפסד: MSE לשמונת הממסרים שבשקף, ו-Cross-Entropy לממסרים של ניסוי הקידוד.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">These are the eight relays, from zero parameters to about twenty-six thousand.</p>
<p dir="ltr">Two are classical and have no parameters. Amplify-and-forward passes the signal on, noise included. Decode-and-forward decides which symbol was sent and transmits a clean copy.</p>
<p dir="ltr">Six are learned: a 169-parameter MLP with a five-sample window; a hybrid that runs its own MLP at low SNR and switches to DF at high SNR; a variational autoencoder; a Transformer; and simplified versions of Mamba and Mamba-2, which use only six of the eleven samples in their window.</p>
<p dir="ltr">Each learned relay was trained once, on BPSK in white noise, and then used unchanged. A ninth relay, a conditional GAN, was implemented but not evaluated.</p>

<p dir="ltr">MSE Has being chosen because the learned relays were formulated as signal-to-symbol mappings rather than probabilistic classifiers. The objective during training was to reconstruct the transmitted BPSK symbol from a noisy observation. MSE provides a natural regression objective for this task and allows us to use a consistent training procedure across all architectures. Cross-entropy would also be a valid alternative if the networks were formulated to output symbol probabilities. However, comparing these loss functions was outside the scope of this study.</p>

<p dir="ltr">In the coding experiment the MSE-trained relays were not reused. Separate relays were trained for the coded setting as classifiers over the four QPSK symbols, with a softmax output and cross-entropy loss. The main one is a 756-parameter MLP (42→16→4), trained on coded frames at 5, 10 and 15 dB; its hard and soft read-outs both come from those probabilities. The coded Mamba relay, evaluated only in the unweighted study, is also a four-class classifier trained with cross-entropy. So the thesis uses both losses: MSE for the eight relays on this slide, and cross-entropy for the coded relays.</p>

## 5. AF and DF: two classical relays, no parameters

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

## 6. MLP: 169 parameters over a 5-sample window

<p dir="ltr"><b>MLP – Multi-Layer Perceptron</b></p>

<p dir="rtl">ה-MLP הוא הממסר הנלמד הפשוט ביותר מבין הממסרים שנבחנו. הרשת מקבלת חמש דגימות של הרכיב הממשי או של הרכיב המדומה של האות המתקבל. היא כוללת שכבה נסתרת אחת של 24 נוירונים עם פונקציית אקטיבציה ReLU, ונוירון יחיד בשכבת היציאה עם פונקציית אקטיבציה tanh. בסך הכול, הרשת כוללת 169 פרמטרים נלמדים, בהתאם למשוואה 2.9.</p>

<p dir="rtl">הרשת מעבדת את הדגימה הנוכחית ואת שתי הדגימות השכנות מכל צד, ומפיקה אומדן רך (Soft Estimate) של הרכיב המשודר, שערכו המקורי הוא פלוס 1 או מינוס 1. הרכיב הממשי (In-Phase) והרכיב המדומה (Quadrature) מעובדים בנפרד באמצעות אותה רשת ובאותן משקולות, כפי שמתואר במשוואה 4.16.</p>

<p dir="rtl">כדי להבין מה הרשת לומדת, ניתן להסתכל על התוחלת המותנית (Posterior Mean) של סימבול BPSK בהינתן תצפית בתנאי רעש גאוסי:</p>

<p dir="ltr">E[X|Y=y]=tanh(y/sigma^2)</p>

<p dir="ltr">\\[ \mathbb{E}[X\mid Y=y]=\tanh\left(\frac{y}{\sigma^2}\right) \\]</p>

<p dir="rtl">כאשר \\(\sigma^2\\) היא שונות הרעש.</p>

<p dir="rtl">פונקציה זו מתארת מעבר רך בין מינוס 1 לפלוס 1. ככל ששונות הרעש קטנה, המעבר נעשה חד יותר ומתקרב להחלטה קשיחה, בדומה לממסר DF. הרשת לומדת מיפוי לא-ליניארי מהסוג הזה מתוך נתוני האימון.</p>

<p dir="rtl">חשוב להדגיש שהרשת אינה מקבלת באופן ישיר מידע על משרעת הערוץ (Channel Magnitude), אך פעולת ה-Zero-Forcing שמתבצעת לפני הכניסה לרשת כן משתמשת במקדם הערוץ.</p>

<p dir="rtl">הרשת אומנה פעם אחת בלבד, באמצעות פונקציית ההפסד MSE, בהתאם למשוואה 2.8, על 25,000 דגימות BPSK ברמות SNR של 5, 10 ו-15 dB. לאחר האימון, הרשת הופעלה ללא כל שינוי במשקולות וללא אימון מחדש על אותות QPSK בתנאי Rayleigh Fading.</p>

<p dir="rtl"><b>אם ישאלו מדוע הרשת קטנה כל כך</b></p>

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

## 7. Hybrid: the MLP below a 5 dB switch, DF above it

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

## 8. VAE: 1,777 parameters and an 8-number latent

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
<p dir="rtl">• Latent Representation: עדיף לומר שהרשת לומדת ייצוג סמוי הסתברותי של החלון הרועש, ולא שהיא לומדת את התפלגות החלון הרועש עצמו.</p>
<p dir="rtl">• Compact Representation: לא הייתי משתמש במונח &quot;ייצוג קומפקטי&quot;, מכיוון שהקלט כולל שבעה ממדים ואילו המרחב הסמוי כולל שמונה ממדים.</p>
<p dir="rtl">• Variance: כדאי לוודא האם ה-Encoder מפיק</p>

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

## 9. Transformer: attention over 11 samples, past and future

<p dir="rtl"><b>Transformer – עברית</b></p>

<p dir="rtl">ממסר ה-Transformer פועל על חלון של 11 דגימות, הכולל את הדגימה הנוכחית, חמש דגימות מהעבר וחמש מהעתיד. הרכיב הממשי והרכיב המדומה מעובדים בנפרד.</p>

<p dir="rtl">כל דגימה ממופה לווקטור בעל 32 ממדים, בתוספת Positional Encoding. לאחר מכן, הייצוג עובר דרך שתי שכבות Encoder, שכל אחת כוללת ארבעה ראשי Attention, רשת Feedforward ברוחב 64, חיבורי Residual ו-Layer Normalization.</p>

<p dir="rtl">הפלט המתאים לדגימה המרכזית עובר דרך שכבות בגודל 32, 16 ונוירון יציאה עם tanh. לפלט מתווספת הדגימה המקורית, כך שהרשת לומדת תיקון לדגימה הרועשת, ולא את הסימבול מאפס.</p>

<p dir="rtl">בסך הכול, הרשת כוללת 17,697 פרמטרים נלמדים.</p>

<p dir="rtl">מנגנון ה-Attention פועל ללא מסכה, ולכן, בניגוד לממסרי ה-Mamba שנבחנו, ה-Transformer יכול להשתמש גם בדגימות עתידיות.</p>

<p dir="rtl"><b>אם ישאלו על ביצועי ה-Transformer:</b></p>

<p dir="rtl">בתצורת הבסיס, ביצועיו היו פחות טובים מאלו של הממסרים הפשוטים ברמות SNR נמוכות. גם בערוצים בעלי זיכרון, תחת תקציב פרמטרים דומה, הוא לא השיג ביצועים טובים יותר מה-MLP.</p>

<p dir="ltr"><b>Transformer – English</b></p>

<p dir="ltr">The Transformer operates on an eleven-sample window, including the current sample, five past samples, and five future samples. The real and imaginary components are processed separately.</p>

<p dir="ltr">Each sample is projected into a 32-dimensional vector with positional encoding. Two encoder layers follow, each with four-head self-attention, a feedforward network of width 64, residual connections, and layer normalization.</p>

<p dir="ltr">The centre representation passes through layers of 32 and 16 units, followed by a single tanh output. The original centre sample is added back, so the network learns a correction to the noisy sample rather than estimating the symbol from scratch.</p>

<p dir="ltr">The network contains 17,697 trainable parameters.</p>

<p dir="ltr">Attention is unmasked, allowing the Transformer to use future samples, unlike the evaluated Mamba relays.</p>

<p dir="ltr"><b>If asked about the Transformer’s performance:</b></p>

<p dir="ltr">In the canonical setup, it underperformed the simpler relays at low SNR. On channels with memory, under similar parameter budgets, it did not outperform the MLP either.</p>

<p dir="rtl">כדאי לשמור את ההסבר על השהיית ההחלטה של חמישה סימבולים להשוואת המורכבות החישובית בהמשך.</p>

## 10. Simplified Mamba-S6: a causal scan that sees 6 of 11 samples

<p dir="rtl"><b>Mamba – עברית</b></p>

<p dir="rtl">ממסר ה-Mamba מבוסס על מודל מרחב מצבים (State-Space Model). הרשת מעבדת את הדגימות לפי סדרן ושומרת וקטור מצב פנימי בעל 16 ממדים, שמתעדכן בכל דגימה. עדכון המצב תלוי בקלט, ומכאן המונח Selective.</p>

<p dir="rtl">הרשת כוללת שני בלוקים, שכל אחד מהם כולל Layer Normalization, הרחבת הייצוג מ-32 ל-64 ממדים עם פונקציית אקטיבציה SiLU, מנגנון Selective Scan ומיפוי חזרה ל-32 ממדים עם Residual Connection.</p>

<p dir="rtl">משוואות ה-Selective Scan המוצגות בשקף מבוססות על המימוש בקוד. הן מתארות דיסקרטיזציה התלויה בקלט, עדכון רקורסיבי של המצב ומיפוי ליניארי של המצב לפלט, בתוספת Skip Connection.</p>

<p dir="rtl">הסריקה מתבצעת בכיוון אחד בלבד, והפלט נלקח מהמיקום המרכזי בחלון. לכן, הרשת משתמשת רק בשש מתוך 11 הדגימות — הדגימה הנוכחית וחמש דגימות מהעבר, ללא דגימות עתידיות.</p>

<p dir="rtl">מדובר בגרסה מפושטת של Mamba, ללא Depthwise Convolution וללא מנגנון Gating. בסך הכול, הרשת כוללת 24,001 פרמטרים, כולל הפרמטרים של מיפוי \\(C\\), שאינו בשימוש בפועל.</p>

<p dir="rtl"><b>אם ישאלו כיצד מתקבל הפלט:</b></p>

<p dir="rtl">מנגנון הפלט וה-Skip Connection זהים לאלו של ה-Transformer. הרשת לומדת תיקון לדגימה הרועשת ולא את הסימבול מאפס.</p>

<p dir="ltr"><b>Mamba – English</b></p>

<p dir="ltr">The Mamba relay is based on a state-space model. It processes the samples sequentially and maintains a 16-dimensional internal state that is updated at each sample. The state transitions are input-dependent, which is what makes the model selective.</p>

<p dir="ltr">The network consists of two blocks, each containing layer normalization, an expansion from 32 to 64 dimensions with SiLU activation, a selective scan, and a projection back to 32 dimensions with a residual connection.</p>

<p dir="ltr">The selective scan equations shown on the slide follow the actual code implementation. They describe input-dependent discretization, recursive state updates, and a linear mapping from the state to the output, together with a skip connection.</p>

<p dir="ltr">The scan is causal, and the output is taken from the centre of the window. Therefore, the network uses only six of the eleven samples: the current sample and five past samples, without using future samples.</p>

<p dir="ltr">This is a simplified version of Mamba, without depthwise convolution or gating. It contains 24,001 parameters, including the unused C projection.</p>

<p dir="ltr"><b>If asked how the output is obtained:</b></p>

<p dir="ltr">The readout and skip connection are identical to those of the Transformer. The network learns a correction to the noisy sample rather than estimating the transmitted symbol from scratch.</p>

<p dir="rtl"><b>נקודה חשובה להגנה:</b> כדאי להדגיש שמדובר במימוש מפושט של Mamba ולא בארכיטקטורה המקורית המלאה. בנוסף, בהשוואה ל-Transformer, העיבוד הסיבתי אינו דורש המתנה לדגימות עתידיות, ולכן אינו מוסיף השהיית החלטה הנובעת מהמתנה כזו.</p>

## 11. Simplified Mamba-2 SSD: the same scan, in gated chunks

<p dir="rtl"><b>Mamba-2 – עברית</b></p>

<p dir="rtl">ממסר ה-Mamba-2 מחליף את הסריקה הסדרתית של Mamba במנגנון סריקה המבוסס על חלוקה למקטעים (Chunked Scan). בתוך כל מקטע של שמונה דגימות מופעל Kernel סיבתי, המיוצג באמצעות מטריצה משולשת תחתונה, כאשר המצב הפנימי מועבר ממקטע למקטע.</p>

<p dir="rtl">המטריצה \\(M\\), המוצגת במשוואה הראשונה בשקף, מתאפסת מעל האלכסון הראשי. כך מובטח שכל פלט תלוי רק בדגימה הנוכחית ובדגימות הקודמות לה.</p>

<p dir="rtl">כל בלוק כולל שני ענפים: ענף המבוסס על שכבת SSD עם הרחבת הייצוג ופונקציית אקטיבציה SiLU, וענף בקרה (Gate) עם פונקציית Sigmoid. הפלטים של שני הענפים מוכפלים זה בזה, ממופים חזרה ל-32 ממדים ומתווספים ל-Residual Connection.</p>

<p dir="rtl">בדומה ל-Mamba-S6, הפלט נלקח מהמיקום המרכזי בחלון, ולכן הרשת משתמשת רק בשש מתוך 11 הדגימות, ללא דגימות עתידיות.</p>

<p dir="rtl">הרשת כוללת 26,179 פרמטרים נלמדים, והיא הממסר הגדול ביותר מבין הממסרים שנבחנו.</p>

<p dir="rtl">גם כאן מדובר במימוש מפושט של הארכיטקטורה המקורית, ללא Depthwise Convolution ועם Sigmoid Gate במקום מנגנון ה-SiLU המנורמל. הפרמטרים \\(A\\) מאותחלים לערכי הלוגריתם של המספרים 1 עד 16, ובמהלך האימון נעשה שימוש ב-Gradient Clipping עם נורמה מרבית של 1.</p>

<p dir="rtl"><b>אם ישאלו על יציבות תוצאות האימון:</b></p>

<p dir="rtl">בהרצות החוזרות בערוץ עם ISI, הפער בין התוצאות שהתקבלו עבור אתחולים אקראיים שונים (Random Seeds) הצטמצם מיותר מ-3.28 dB ל-0.97 dB, מבלי לשנות את מסקנות המחקר.</p>

<p dir="ltr"><b>Mamba-2 – English</b></p>

<p dir="ltr">Mamba-2 replaces Mamba&#x27;s sequential scan with a chunked scan. Within each chunk of eight samples, it applies a causal, lower-triangular kernel, while carrying the internal state from one chunk to the next.</p>

<p dir="ltr">The matrix \\(M\\), shown in the first equation on the slide, is zero above the main diagonal, ensuring that each output depends only on the current and previous samples.</p>

<p dir="ltr">Each block contains two branches: an SSD layer operating on a SiLU-activated expansion and a sigmoid gate. Their outputs are multiplied, projected back to 32 dimensions, and added to the residual.</p>

<p dir="ltr">Like Mamba-S6, the output is taken from the centre of the window, so it uses only six of the eleven samples, without accessing future samples.</p>

<p dir="ltr">With 26,179 trainable parameters, it is the largest relay evaluated in this study.</p>

<p dir="ltr">This is also a simplified implementation, without depthwise convolution and with a sigmoid gate replacing the original normalized SiLU gating mechanism. The \\(A\\) parameters are initialized to the logarithms of the integers from 1 to 16, and gradient clipping is applied with a maximum norm of one.</p>

<p dir="ltr"><b>If asked about training stability:</b></p>

<p dir="ltr">In the repeated experiments on the ISI channel, the spread across random seeds decreased from over 3.28 dB to 0.97 dB, without changing the conclusions of the study.</p>

<p dir="rtl"><b>נקודה חשובה להגנה:</b> כדאי להדגיש שהיתרון העקרוני של Mamba-2 הוא האפשרות לעיבוד מקבילי בתוך המקטעים, תוך שמירה על סיבתיות. עם זאת, אין להסיק מכך בהכרח שהמימוש שנבדק מהיר יותר בפועל.</p>

<p dir="rtl">בנוסף, בתשובה על יציבות האימון כדאי לציין במפורש איזה מדד נמדד ב-dB בעת ההשוואה בין ה-Random Seeds.</p>

## 12. Training settings of every learned relay, as run

<p dir="rtl"><b>הגדרות האימון – Training Configuration</b></p>

<p dir="rtl">טבלה זו, טבלה 4.2 בעבודת המחקר, מרכזת את הגדרות האימון של כל הממסרים הנלמדים, כפי שיושמו בפועל.</p>

<p dir="rtl">כל המודלים אומנו במשך 100 אפוקים על אותות BPSK בתנאי רעש גאוסי לבן, באמצעות האופטימייזר Adam ופונקציית ההפסד MSE, ללא שינוי מתוזמן של קצב הלמידה (Learning Rate Scheduler). במודל ה-VAE נוסף לפונקציית ההפסד איבר KL עם מקדם \\(\beta=0.1\\).</p>

<p dir="rtl">ההבדלים העיקריים בהגדרות האימון הם בין שתי קבוצות:</p>

<p dir="rtl">• ה-MLP והממסר ההיברידי אומנו בקצב למידה של \\(10^{-2}\\), עם Batch Size של 32, ונשמרו המשקולות מהאפוק האחרון.</p>
<p dir="rtl">• ה-VAE ומודלי הרצף (Sequence Models) אומנו בקצב למידה של \\(10^{-3}\\), עם Batch Size של 64.</p>

<p dir="rtl">במודלי הרצף, 15% מחלונות הדגימות הוקצו לקבוצת ולידציה (Validation Set), ונשמרו המשקולות מהאפוק שבו התקבל הערך הנמוך ביותר של פונקציית ההפסד באימון. רק במודל Mamba-2 נעשה שימוש ב-Gradient Clipping.</p>

<p dir="rtl">חשוב להדגיש שהגדרות האימון המוצגות בטבלה הן אלו ששימשו בפועל בניסויים. לכן, מסקנות עבודת המחקר מתייחסות למימושים הספציפיים של המודלים שנבחנו, ולא לארכיטקטורות באופן כללי.</p>

<p dir="rtl"><b>אם ישאלו האם הגדרות האימון הותאמו לכל מודל:</b></p>

<p dir="rtl">עבודת המחקר מתעדת את הגדרות האימון כפי שיושמו בפועל. בחירת רמות ה-SNR באימון הייתה החלטה תכנונית, ולא נערך ניסוי נפרד לבחינת השפעת האימון ברמת SNR יחידה (Single-SNR Ablation).</p>

<p dir="ltr"><b>Training Configuration – English</b></p>

<p dir="ltr">This table, Table 4.2 in the thesis, summarizes the training configurations of all learned relays as implemented.</p>

<p dir="ltr">All models were trained for 100 epochs on BPSK signals in white Gaussian noise, using the Adam optimizer and MSE loss, without a learning rate scheduler. The VAE additionally includes a KL divergence term with \\(\beta=0.1\\).</p>

<p dir="ltr">The main differences in training configurations are between two groups:</p>

<p dir="ltr">• The MLP and the hybrid relay use a learning rate of \\(10^{-2}\\) and a batch size of 32, retaining the weights from the final epoch.</p>
<p dir="ltr">• The VAE and the sequence models use a learning rate of \\(10^{-3}\\) and a batch size of 64.</p>

<p dir="ltr">The sequence models hold out 15% of their sample windows for validation and retain the weights from the epoch with the lowest training loss. Only Mamba-2 uses gradient clipping.</p>

<p dir="ltr">Importantly, the table reports the training configurations actually used in the experiments. Therefore, the conclusions of this study apply to the specific model implementations evaluated, rather than to the architectures in general.</p>

<p dir="ltr"><b>If asked whether the training settings were tuned for each model:</b></p>

<p dir="ltr">The thesis documents the training configurations as implemented. The choice of training SNR levels was a design decision, and no single-SNR training ablation was conducted.</p>

<p dir="rtl"><b>נקודה חשובה להגנה:</b> כדאי לוודא בקוד האם בחירת המשקולות התבססה על Training Loss או על Validation Loss, ומה היה תפקידם של 15% מחלונות הדגימות שהופרדו מנתוני האימון. בנוסח הנוכחי שמרתי על Training Loss, בהתאם לתיאור שסיפקת.</p>

## 13. Data sets and training runs

<p dir="rtl"><b>נתוני האימון והיקף הניסויים – עברית</b></p>

<p dir="rtl">השקף מציג את כמות נתוני האימון של כל מודל ואת מספר הרצות האימון שבוצעו במסגרת עבודת המחקר.</p>

<p dir="rtl">ה-MLP והממסר ההיברידי אומנו על 25,000 דגימות, ואילו ה-VAE ומודלי הרצף אומנו על 50,000 דגימות, בחלוקה שווה בין רמות ה-SNR שנבחרו לאימון. במודלי הרצף בלבד, 15% מחלונות הדגימות, שהם 7,495 חלונות, הוקצו לקבוצת ולידציה לצורך מדידת הדיוק.</p>

<p dir="rtl">תנאי הבדיקה היו זהים לכל הממסרים: 11 רמות SNR, ובכל אחת מהן 10 הרצות של 10,000 ביטים. בסך הכול, 1.1 מיליון ביטים לכל ממסר. השימוש באותם Random Seeds עבור כל הממסרים מאפשר לבצע השוואה מזווגת (Paired Comparison).</p>

<p dir="rtl">בהשוואה הבסיסית, כל רשת אומנה פעם אחת. בהמשך, ביצעתי אימון חוזר לכל רשת תחת אותו תקציב אימון. בנוסף, עבור ה-MLP ביצעתי שתי הרצות אימון עם אותו Seed, שהניבו תוצאות זהות.</p>

<p dir="rtl">בניסויים הנוספים בוצעו יותר הרצות. בבדיקת השפעת גודל הרשת (Size Sweep) נעשה שימוש בשלושה Seeds לכל אחת מ-148 התצורות. בניסויים בערוצים בעלי זיכרון נעשה שימוש בשלושה Seeds לכל שילוב של מודל וערוץ, ובסך הכול בוצעו 36 הרצות.</p>

<p dir="rtl"><b>אם ישאלו מדוע בהשוואה הבסיסית בוצעה הרצת אימון אחת בלבד:</b></p>

<p dir="rtl">זוהי מגבלה המצוינת במפורש בעבודת המחקר. רווחי הסמך בהשוואה הבסיסית אינם מביאים בחשבון את השונות הנובעת מאימון מחדש של הרשתות. מסיבה זו, הוספתי הרצות אימון חוזרות וניסויים המבוססים על שלושה Seeds שונים.</p>

<p dir="ltr"><b>Training Data and Experimental Scope – English</b></p>

<p dir="ltr">This slide summarizes the amount of training data used for each model and the number of training runs conducted in the study.</p>

<p dir="ltr">The MLP and the hybrid relay were trained on 25,000 samples, while the VAE and the sequence models were trained on 50,000 samples, evenly distributed across the training SNR levels. Only the sequence models hold out 15% of their sample windows, corresponding to 7,495 windows, for validation accuracy reporting.</p>

<p dir="ltr">All relays were evaluated under identical test conditions: 11 SNR points, each with 10 trials of 10,000 bits, resulting in 1.1 million bits per relay. The same random seeds were used across all relays, enabling paired comparisons.</p>

<p dir="ltr">In the canonical comparison, each network was trained once. I subsequently retrained each network using the same training budget. For the MLP, I also conducted two training runs with the same seed, which produced identical results.</p>

<p dir="ltr">The additional experiments involved more training runs. The size sweep used three seeds for each of the 148 configurations. The experiments on channels with memory used three seeds per model and channel combination, resulting in 36 training runs.</p>

<p dir="ltr"><b>If asked why only one training run was used in the canonical comparison:</b></p>

<p dir="ltr">This is a stated limitation of the thesis. The confidence intervals in the canonical comparison do not account for retraining variability. This is why I included additional training runs and three-seed experiments.</p>

<p dir="rtl"><b>נקודות חשובות להגנה</b></p>

<p dir="rtl">• <b>Reproducibility – שחזור תוצאות:</b> אימונים עם אותו Seed בוחנים את היכולת לשחזר את התוצאות.</p>
<p dir="rtl">• <b>Robustness – יציבות התוצאות:</b> אימונים עם Seeds שונים בוחנים את רגישות הביצועים לאקראיות בתהליך האימון.</p>
<p dir="rtl">• <b>Confidence Intervals – רווחי סמך:</b> יש להבחין בין אי-הוודאות הנובעת מניסויי הבדיקה לבין השונות הנובעת מאימון מחדש.</p>

<p dir="rtl">כדאי להדגיש את ההבחנה הזאת כאשר תציג את רווחי הסמך בתוצאות ה-BER.</p>

## 14. What they were trained on, and how training went

<p dir="rtl"><b>נתוני האימון והקשר לביצועי המודלים – עברית</b></p>

<p dir="rtl">על אילו נתונים אומנו הרשתות? הרשתות אומנו על חלונות של דגימות BPSK רועשות, בתנאי רעש גאוסי לבן וללא דעיכת ערוץ (Fading), ברמות SNR של 5, 10 ו-15 dB, למעט הממסר ההיברידי שאומן ברמות SNR נמוכות יותר.</p>

<p dir="rtl">מטרת האימון הייתה לשחזר את הסימבול ששודר במרכז החלון, שערכו פלוס 1 או מינוס 1. לאחר האימון, הרשתות הופעלו ללא שינוי במשקולות על אותות QPSK בתנאי Rayleigh Fading, בנפרד עבור הרכיב הממשי והרכיב המדומה.</p>

<p dir="rtl">עבור הממסרים בהשוואה הבסיסית, ערכי פונקציית ההפסד לאורך האימון והמודלים המאומנים המקוריים לא נשמרו בארכיון. לכן, הערכת הביצועים שלהם מבוססת על ה-BER בנתוני הבדיקה בלבד, ולא ניתן היה למדוד את הפער בין ביצועי האימון לביצועי הבדיקה.</p>

<p dir="rtl">עם זאת, בניסוי שנערך תחת תקציב פרמטרים שווה, קיימים רישומי אימון עבור שמונה אתחולים שונים של Transformer וארבעה של Mamba-S6. שיעור השגיאה על חלונות הדגימות שהוקצו לוולידציה נע בין 0.1% ל-0.3%, כלומר דיוק של 99.7% עד 99.9%.</p>

<p dir="rtl"><b>הממצא המרכזי בשקף</b> הוא שאחת מהרצות האימון של ה-Transformer הסתיימה עם ערך Loss גבוה בערך פי 12 משאר ההרצות, למרות שרמת הדיוק שלה הייתה כמעט זהה. הירידה בביצועים של מודל זה התגלתה רק ברמות SNR גבוהות.</p>

<p dir="rtl">מכאן עולה שדיוק גבוה במהלך תהליך האימון אינו מדד מספיק לזיהוי מודל שאינו מכליל היטב לתנאי הבדיקה.</p>

<p dir="rtl"><b>אם ישאלו האם ה-Training Loss יכול לנבא את הפגיעה בביצועים:</b></p>

<p dir="rtl">שלושה מערכי הפגיעה בביצועים הם חסמים תחתונים ולא ערכים מדויקים. לכן, חישוב מתאם המתייחס אליהם כאל ערכים מדויקים אינו מוצדק, ועבודת המחקר אינה טוענת לקיומו של מתאם כזה.</p>

<p dir="ltr"><b>Training Data and Model Performance – English</b></p>

<p dir="ltr">What were the networks trained on? They were trained on windows of noisy BPSK samples in white Gaussian noise, without fading, at SNR levels of 5, 10, and 15 dB, except for the hybrid relay, which was trained at lower SNR levels.</p>

<p dir="ltr">The training target was the transmitted centre symbol, either +1 or −1. After training, the networks were applied unchanged to QPSK under Rayleigh fading, processing the real and imaginary components separately.</p>

<p dir="ltr">For the canonical relays, the per-epoch loss values and the original trained models were not archived. Therefore, their performance is evaluated solely on test BER, and the gap between training and test performance could not be measured.</p>

<p dir="ltr">Training records are available for the equal-parameter-budget study: eight Transformer initializations and four Mamba-S6 initializations. The error rate on the held-out windows ranges from approximately 0.1% to 0.3%, corresponding to an accuracy of 99.7% to 99.9%.</p>

<p dir="ltr"><b>The key finding</b> is that one Transformer training run ended with approximately twelve times the training loss of the other runs, despite achieving nearly identical accuracy. Its performance degradation became apparent only at high SNR.</p>

<p dir="ltr">This demonstrates that high accuracy during the training process alone is insufficient to identify a model that generalizes poorly to the test conditions.</p>

<p dir="ltr"><b>If asked whether training loss predicts the performance penalty:</b></p>

<p dir="ltr">Three of the reported performance penalties are lower bounds rather than exact values. Therefore, a correlation analysis treating them as exact observations is not justified, and the thesis does not claim such a correlation.</p>

<p dir="rtl"><b>דגשים לדיוק מדעי בהגנה:</b></p>

<p dir="rtl">• הוספתי את ההסתייגות לגבי הממסר ההיברידי, שאומן ב-2, 4 ו-6 dB.</p>
<p dir="rtl">• עדיף להבחין בין Training Accuracy לבין Validation Accuracy, משום שהדיוק המדווח נמדד על חלונות שלא השתתפו באימון.</p>
<p dir="rtl">• הממצא מדגיש את ההבדל בין דיוק בזיהוי סימבולים בתנאי האימון לבין יכולת ההכללה (Generalization) לתנאי ערוץ שונים.</p>

<p dir="rtl">כדאי להדגיש את ההבחנה האחרונה כאשר תציג את תוצאות ה-BER ברמות SNR גבוהות.</p>

## 15. Five hypotheses, stated before the results

<p dir="rtl"><b>השערות המחקר – עברית</b></p>

<p dir="rtl">לפני ביצוע הניסויים, הגדרתי חמש השערות מחקר, המוצגות כאן כפי שנוסחו בעבודת המחקר.</p>

<p dir="rtl">• <b>השערה 1:</b> ברמות SNR נמוכות, בין 0 ל-4 dB, חלק מהממסרים הנלמדים ישיגו BER נמוך יותר מממסר AF.</p>
<p dir="rtl">• <b>השערה 2:</b> ברמות SNR של 6 dB ומעלה, ממסר DF ישיג BER נמוך יותר מכל הממסרים הנלמדים.</p>
<p dir="rtl">• <b>השערה 3:</b> קיים גודל מודל אופטימלי שבו ה-BER מגיע למינימום, והגדלת המודל מעבר לנקודה זו תוביל לירידה בביצועים.</p>
<p dir="rtl">• <b>השערה 4:</b> כאשר משווים בין הארכיטקטורות תחת תקציב אחיד של כ-3,000 פרמטרים, ההבדלים בביצועים ביניהן יהפכו לזניחים.</p>
<p dir="rtl">• <b>השערה 5 – ההשערה המרכזית:</b> בתנאים שבהם ממסרים ללא זיכרון מתקשים להתמודד עם זיכרון הערוץ או עם עיוות היוצר הטיה, רשת MLP קטנה המבוססת על חלון דגימות תוכל לצמצם את הפגיעה בביצועים, ללא צורך בידע על מימוש הערוץ בכל בלוק.</p>

<p dir="rtl">כפי שנראה בהמשך, תוצאות הניסויים לא תמכו בשתיים מהשערות המחקר.</p>

<p dir="rtl">לגבי ההשערה החמישית, חשוב להדגיש שהיתרון הצפוי על פני AF ו-DF נובע במידה רבה מבחירת ערוצים שבהם הממסרים הקלאסיים הללו מוגבלים מטבעם. לכן, המבחן המשמעותי יותר הוא ההשוואה מול גלאים המבוססים על מודל הערוץ (Model-Based Detectors).</p>

<p dir="ltr"><b>Research Hypotheses – English</b></p>

<p dir="ltr">Before conducting the experiments, I formulated five research hypotheses, presented here as stated in the thesis.</p>

<p dir="ltr">• <b>Hypothesis 1:</b> At low SNR, between 0 and 4 dB, some learned relays achieve a lower BER than AF.</p>
<p dir="ltr">• <b>Hypothesis 2:</b> From 6 dB onwards, DF achieves a lower BER than all learned relays.</p>
<p dir="ltr">• <b>Hypothesis 3:</b> There is an optimal model size at which the BER reaches a minimum, and increasing the model size beyond this point eventually degrades performance.</p>
<p dir="ltr">• <b>Hypothesis 4:</b> Under an equal budget of approximately 3,000 parameters, the performance differences between architectures become negligible.</p>
<p dir="ltr">• <b>Hypothesis 5 – the central hypothesis:</b> Under conditions where memoryless relays struggle due to channel memory or biased distortion, a small window-based MLP can mitigate the performance degradation without requiring per-block channel knowledge.</p>

<p dir="ltr">As we will see later, the experimental results did not support two of these hypotheses.</p>

<p dir="ltr">Regarding the fifth hypothesis, the expected advantage over AF and DF is largely motivated by the choice of channels under which these classical relays are inherently limited. Therefore, the more meaningful test is the comparison with model-based detectors.</p>

<p dir="rtl"><b>נקודות לדיוק מדעי בהגנה</b></p>

<p dir="rtl"><b>השערה 2:</b> יש להבחין בין ביצועים טובים יותר באופן מוחלט לבין ביצועים טובים לפחות באותה מידה. ההשערה המקורית מניחה יתרון של DF, בעוד שהתוצאות מצביעות גם על מקרים של ביצועים דומים.</p>

<p dir="rtl"><b>השערה 5:</b> חשוב להבהיר שהרשת אינה מקבלת מידע מפורש על מימוש הערוץ בכל בלוק, אך פעולת ה-Zero-Forcing המקדימה כן משתמשת במקדם הערוץ. אין כאן מערכת עיוורת לחלוטין (Fully Blind System).</p>

<p dir="rtl">בהצגה בעל פה, כדאי להדגיש שהשערות המחקר נוסחו לפני ביצוע הניסויים, ושגם אי-תמיכה בהשערה היא תוצאה מחקרית בעלת ערך.</p>

<!-- section: Canonical comparison -->

## 16. The canonical comparison

<p dir="rtl"><b>ההשוואה הבסיסית – Canonical Comparison</b></p>

<p dir="rtl">נתחיל בהשוואה הבסיסית. מטרת הניסוי היא לבחון האם הממסרים הנלמדים יכולים להשיג ביצועי BER טובים יותר מהממסרים הקלאסיים AF ו-DF, בתנאים של ערוץ ללא זיכרון, כאשר מקדמי הערוץ ידועים במקלטים.</p>

<p dir="rtl">כל תנאי המערכת נשארים קבועים, ורק פונקציית הממסר משתנה. כך ניתן להשוות באופן ישיר בין ביצועי הממסרים השונים תחת תנאים זהים.</p>

<p dir="rtl">זהו הניסוי המבוקר ביותר בעבודת המחקר, והוא נועד לבחון את ארבע השערות המחקר הראשונות.</p>

<p dir="ltr"><b>Canonical Comparison – English</b></p>

<p dir="ltr">Let&#x27;s begin with the canonical comparison. The objective is to determine whether learned relays can achieve better BER performance than the classical AF and DF relays over memoryless channels, with known channel coefficients at the receivers.</p>

<p dir="ltr">All system conditions remain fixed, and only the relay function changes, allowing a direct comparison of relay performance under identical conditions.</p>

<p dir="ltr">This is the most controlled experiment in the thesis, and it addresses the first four research hypotheses.</p>

## 17. Learned relays track DF; they beat only the weak AF

<p dir="rtl"><b>תוצאות ההשוואה הבסיסית – עברית</b></p>

<p dir="rtl">שקף זה מציג את תוצאות ההשוואה הבסיסית בין הממסרים.</p>

<p dir="rtl">ניתן לראות שהממסרים הנלמדים הפשוטים — ה-MLP, הממסר ההיברידי וה-VAE — מציגים ביצועים קרובים מאוד לאלו של DF. ההפרש ב-BER אינו עולה על 0.004, ובמבחנים הסטטיסטיים המזווגים אף אחד מהם לא הציג יתרון מובהק על פני DF.</p>

<p dir="rtl">הסבר אפשרי לכך הוא שעבור כל רכיב, ממשי או מדומה, הסימן של התוחלת המותנית (Posterior Mean) זהה להחלטת ה-MAP בתנאי האימון. לכן, רשת שלמדה היטב את פונקציית הסף הרך עשויה לקבל החלטות דומות לאלו של DF, כאשר ההבדל העיקרי הוא במשרעת הערכים המשודרים. חשוב להדגיש שזוהי פרשנות אפשרית לתוצאות, ולא מנגנון שבודד ואומת בניסוי.</p>

<p dir="rtl">לצורך אימות הסימולטור, השוויתי את ביצועי ה-DF שנמדדו בסימולציה לביטוי האנליטי עבור מערכת דו-הופית. התקבלה התאמה עם סטייה של עד 3.6%, התומכת בתקינות הסימולטור בתרחיש זה.</p>

<p dir="rtl">התוצאות תומכות בהשערת המחקר הראשונה, אך חשוב לבחון את גודל היתרון. מימוש ה-AF רגיש במיוחד לאירועי דעיכה עמוקה, מכיוון שבתנאי Rayleigh Fading התוחלת של הספק הרעש לאחר Zero-Forcing היא אינסופית. בהשוואה למימושים קונבנציונליים של AF, היתרון של ה-MLP ב-0 dB מצטמצם ל-0.3 עד 0.7 נקודות אחוז בלבד.</p>

<p dir="rtl">החל מ-6 dB, ממסר DF משיג ביצועים טובים לפחות כמו כל אחד מהממסרים הנלמדים, ללא פרמטרים נלמדים.</p>

<p dir="rtl"><b>המסקנה המרכזית היא שבתצורת הבסיס לא נמצא יתרון בביצועים שניתן לייחס באופן ייחודי למנגנון הלמידה.</b></p>

<p dir="ltr"><b>Canonical Comparison Results – English</b></p>

<p dir="ltr">This slide presents the results of the canonical relay comparison.</p>

<p dir="ltr">The simpler learned relays — the MLP, the hybrid relay, and the VAE — closely track DF. Their BER remains within 0.004 of DF, and none of them demonstrates a statistically significant advantage over DF in the paired tests.</p>

<p dir="ltr">One possible explanation is that, for each real or imaginary component, the sign of the posterior mean coincides with the MAP decision under the training conditions. A network that successfully learns a soft threshold may therefore make decisions similar to those of DF, differing primarily in the amplitudes of the transmitted values. This is a plausible interpretation rather than an experimentally isolated mechanism.</p>

<p dir="ltr">As a sanity check, the simulated DF performance was compared with the closed-form expression for a two-hop system. The deviation was at most 3.6%, supporting the validity of the simulator in this scenario.</p>

<p dir="ltr">The results support Hypothesis 1, but the effect size requires context. The implemented AF relay is particularly sensitive to deep fades because, under Rayleigh fading, the expected noise power after zero-forcing is infinite. Compared with conventional AF implementations, the MLP&#x27;s advantage at 0 dB decreases to only 0.3–0.7 percentage points.</p>

<p dir="ltr">From 6 dB onwards, DF matches or outperforms every learned relay, with zero trainable parameters.</p>

<p dir="ltr"><b>The main conclusion is that, in the canonical setup, no performance advantage uniquely attributable to learning was demonstrated.</b></p>

<p dir="rtl"><b>נקודות לדיוק מדעי בהגנה</b></p>

<p dir="rtl">• <b>0.004 BER:</b> מדובר ב-0.4 נקודות אחוז, ולכן עדכנתי גם את הנוסח באנגלית.</p>
<p dir="rtl">• <b>אימות הסימולטור:</b> ההתאמה לביטוי האנליטי תומכת בתקינות הסימולטור, אך אינה מוכיחה שכל רכיביו תקינים.</p>
<p dir="rtl">• <b>Posterior Mean:</b> ההסבר מבוסס על תנאי האימון של BPSK עם רעש גאוסי, ואינו מהווה הוכחה להתנהגות הרשת בתנאי Rayleigh Fading.</p>
<p dir="rtl">• <b>יתרון הלמידה:</b> המסקנה מוגבלת לתצורת הבסיס ולמימושים שנבחנו בעבודת המחקר, ולא לממסרים נלמדים באופן כללי.</p>

<p dir="rtl">כדאי להדגיש את ההבחנה האחרונה לפני המעבר לתוצאות בערוצים בעלי זיכרון.</p>

## 18. Window length matters more than model size

<p dir="rtl"><b>המסר המרכזי של השקף</b></p>
<p dir="rtl">בתנאים שנבחנו במסגרת עבודת המחקר, התאמת אורך חלון הדגימות למאפייני הערוץ נמצאה משמעותית יותר מהגדלת כושר הייצוג של הרשת באמצעות תוספת פרמטרים. ממצא זה גם מסביר מדוע כדאי לבחון את היחס בין ביצועי ה-BER לבין המורכבות החישובית, ולא את ביצועי ה-BER בלבד.</p>

<p dir="rtl"><b>השפעת גודל המודל ואורך חלון הדגימות – עברית</b></p>

<p dir="rtl">לאחר שהשווינו בין הארכיטקטורות השונות, עולה שאלה טבעית: האם הגדלת מספר הפרמטרים אכן משפרת את ביצועי הממסר, או שמודל קטן ופשוט יכול להשיג ביצועים דומים במורכבות חישובית נמוכה יותר?</p>

<p dir="rtl">בנוסף, רציתי לבחון האם ההבדלים בביצועים נובעים מסוג הארכיטקטורה, מגודל המודל או מאורך חלון הדגימות.</p>

<p dir="rtl">תוצאות הניסוי לא תמכו בהשערת המחקר השלישית. לא נמצאה עלייה עקבית ב-BER ככל שמספר הפרמטרים גדל. בנוסף, מכיוון שלא נמדד הפער בין ביצועי האימון לביצועי הבדיקה, איני מייחס את התוצאות לתופעת התאמת יתר (Overfitting).</p>

<p dir="rtl">הגורם שנמצא משמעותי יותר הוא אורך חלון הדגימות, כפי שמוצג בגרף.</p>

<p dir="rtl">בערוצים ללא זיכרון, הרחבת החלון אינה מספקת יתרון, מכיוון שהדגימות השכנות אינן מכילות מידע נוסף על הסימבול הנוכחי. לעומת זאת, בערוצים עם ISI בעלי שלושה מקדמי ערוץ, הגדלת החלון מדגימה אחת לשבע דגימות סיפקה שיפור של יותר מ-8 dB, מכיוון שהחלון הרחב מאפשר לנצל את התלות בין הדגימות הנובעת מזיכרון הערוץ.</p>

<p dir="rtl">בנוסף, נמצא שמודלים קטנים מאוד הספיקו: ארבעה פרמטרים בלבד בשלושה מהערוצים ללא זיכרון, ובין 73 ל-145 פרמטרים בערוצים עם ISI.</p>

<p dir="rtl">גם השערת המחקר הרביעית לא קיבלה תמיכה לאורך כל תחום ה-SNR. עבור מודלים בעלי כ-3,000 פרמטרים, הפיזור היחסי בביצועים בין המודלים ירד מ-17.4% ב-0 dB ל-4.1% ב-20 dB.</p>

<p dir="rtl">עם זאת, ברמות SNR גבוהות, פיזור זה קטן מהשונות בין הרצות אימון שונות של אותו Transformer. לכן, לא ניתן לקבוע שההבדלים בין הארכיטקטורות משמעותיים, אך גם לא ניתן לקבוע שהם נעלמו.</p>

<p dir="rtl"><b>אם ישאלו האם הירידה ל-4.1% מוכיחה שמספר הפרמטרים הוא הגורם לכך:</b></p>

<p dir="rtl">לא. קיימים הבדלים נוספים בין המודלים, ובהם רוחב ועומק הרשת, ממד המצב הפנימי (State Size), מספר הדגימות שבהן המודל משתמש בפועל והגדרות האימון. לכן, לא ניתן לבודד את השפעת מספר הפרמטרים בלבד.</p>

<p dir="ltr"><b>Impact of Model Size and Window Length – English</b></p>

<p dir="ltr">After comparing the different architectures, a natural question arises: does increasing the number of parameters actually improve relay performance, or can a smaller and simpler model achieve comparable performance at a lower computational cost?</p>

<p dir="ltr">I also wanted to investigate whether the performance differences are driven by the architecture itself, the model size, or the window length.</p>

<p dir="ltr">The results do not support Hypothesis 3. No consistent increase in BER was observed as the number of parameters increased. Furthermore, since the training–test performance gap was not measured, I make no claim about overfitting.</p>

<p dir="ltr">A more influential factor is the window length, as shown in this figure.</p>

<p dir="ltr">On memoryless channels, increasing the window length provides no benefit because neighbouring samples carry no additional information about the current symbol. On three-tap ISI channels, increasing the window length from one to seven samples provides a gain of more than 8 dB, because the wider window allows the model to exploit the temporal dependencies introduced by the channel memory.</p>

<p dir="ltr">Moreover, very small models were sufficient: only four parameters on three of the memoryless channels, and between 73 and 145 parameters on the ISI channels.</p>

<p dir="ltr">Hypothesis 4 is also not supported across the entire SNR range. For models with approximately 3,000 parameters, the relative performance spread decreases from 17.4% at 0 dB to 4.1% at 20 dB.</p>

<p dir="ltr">However, at high SNR, this spread is smaller than the run-to-run variability of a single Transformer. Therefore, I cannot establish that the architectural differences are meaningful, nor can I conclude that they disappear.</p>

<p dir="ltr"><b>If asked whether the reduction to 4.1% demonstrates that model size is the cause:</b></p>

<p dir="ltr">No. Network width, depth, state size, effective temporal context, and training configurations also differ across the models. Therefore, the effect of parameter count alone cannot be isolated.</p>

<!-- section: Memory and limited information -->

## 19. Channels with memory and limited information

<p dir="rtl">הקדמה לחלק המרכזי של המחקר – Beyond the Canonical Setup</p>
<p dir="rtl">כעת נעבור לחלק המרכזי של עבודת המחקר, שבו נבחנים תרחישי ערוץ מורכבים יותר, הכוללים זיכרון, עיוותים לא-ליניאריים או מקדמי ערוץ שאינם ידועים לממסר.</p>

<p dir="rtl">בתנאים אלו, ההשוואה המשמעותית אינה רק מול הממסרים הקלאסיים AF ו-DF, אלא בעיקר מול גלאים המבוססים על מודל הערוץ, כגון MAP ו-Viterbi.</p>

<p dir="rtl">מטרתנו היא לבחון האם ממסר נלמד פשוט מסוג MLP, המבוסס על חלון דגימות, יכול להתמודד עם מאפייני הערוץ הללו ללא ידע מפורש על מימוש הערוץ בכל בלוק, תוך שמירה על מורכבות חישובית נמוכה.</p>

<p dir="rtl">לפני שנציג את הניסויים, נתייחס ל-ViterbiNet, גישה רלוונטית מהספרות המשלבת למידה מבוססת נתונים עם אלגוריתם Viterbi, ונציג את ההבדלים בינה לבין הגישה הנבחנת בעבודת המחקר.</p>

<p dir="rtl">חלק זה בוחן את השערת המחקר החמישית ומהווה את התרומה המרכזית של עבודת המחקר.</p>

<p dir="ltr">Beyond the Canonical Setup – English</p>
<p dir="ltr">We now move to the main part of the thesis, where more challenging channel conditions are considered, including channel memory, nonlinear distortion, and channel coefficients that are unknown to the relay.</p>

<p dir="ltr">Under these conditions, the meaningful comparison is not merely against AF and DF, but primarily against model-based detectors, such as MAP and Viterbi.</p>

<p dir="ltr">Our objective is to investigate whether a simple window-based MLP relay can cope with these channel characteristics without explicit per-block channel knowledge, while maintaining low computational complexity.</p>

<p dir="ltr">Before presenting the experiments, we will revisit ViterbiNet, a closely related approach from the literature that combines data-driven learning with the Viterbi algorithm, and highlight the differences between this approach and the one investigated in the thesis.</p>

<p dir="ltr">This part addresses Hypothesis 5 and represents the main contribution of the thesis.</p>

## 20. ViterbiNet: likely examiner questions

<p dir="rtl">שאלות אפשריות של הבוחנים – ViterbiNet</p>
<p dir="rtl">1. גם ViterbiNet בוחן ארכיטקטורות שונות (RNN, LSTM). מה החידוש? החידוש אינו בגיוון הארכיטקטורות, אלא במודל המערכת ובמדד: הרכיב הנלמד פועל בממסר דו־הופי, הביצועים נמדדים ב־BER ביעד, והממסרים ללא Trellis. התרומה היא בחינה שיטתית של ביצועים מול מורכבות, לא עיקרון למידה חדש.</p>
<p dir="rtl">2. למה ViterbiNet לא נכלל בהשוואה? הוא מחוץ להיקף שהוגדר: ממסרים מבוססי חלון מול גלאים קלאסיים מבוססי מודל. זה בסיס השוואה טבעי, והתאמתו לממסר היא כיוון למחקר עתידי.</p>
<p dir="rtl">3. האם ViterbiNet יכול לפעול בממסר? עקרונית כן, אבל צריך להגדיר איך תוצאת הגילוי הופכת לאות משודר, איך מנרמלים הספק ואיך מודדים ביצועים ביעד. כאן נבחנה חלופה פשוטה יותר, ללא Trellis.</p>
<p dir="rtl">4. מה היתרון מול ViterbiNet? פוטנציאלית פשטות ומורכבות נמוכה, כי הממסר ממפה חלון ישירות בלי חיפוש ב־Trellis. בלי השוואה ישירה איני טוען ליתרון מוכח, לא ב־BER ולא במורכבות.</p>
<p dir="rtl">5. למה חשוב שהרשת בממסר ולא במקלט? בממסר הפלט מנורמל ומשודר בהופ רועש נוסף, ולכן גם המשרעת, לא רק הסימן, משפיעה על הגילוי ביעד. גם ב־DF ההופ השני מוסיף שגיאות: ‎P = P1(1−P2) + (1−P1)P2. בממסר עם פלט רך, ביצועי ההופ הראשון לבדם אינם קובעים את ה־BER ביעד.</p>
<p dir="rtl">6. למה MSE אם המדד הוא BER ביעד? הרשתות הוגדרו כרגרסיה שמשחזרת את סימבול ה־BPSK, ו־MSE טבעי לכך, אבל הוא אינו ממזער ישירות את ה־BER ביעד. לא היה אימון מקצה לקצה; אימון שמביא בחשבון את ההופ השני הוא עבודה עתידית.</p>
<p dir="rtl">7. למה Scalar MAP אם יש DF ו־Viterbi? כדי להפריד בין כלל החלטה טוב יותר לדגימה הנוכחית לבין ניצול דגימות שכנות. הוא משתמש במודל הסטטיסטי של הערוץ בלי גילוי רצפים, ולכן הוא נקודת ייחוס בין DF ל־Viterbi, גם אם אינו מבודד לגמרי כל גורם.</p>
<p dir="rtl">8. האם מספר פרמטרים זהה מבטיח השוואה הוגנת? לא. פרמטרים מודדים גודל, לא עלות חישוב או השהיה. לכן העבודה בוחנת בנפרד פרמטרים, הכפלות לסימבול והשהיית החלטה.</p>
<p dir="rtl">9. האם הממסר באמת ללא ידע על הערוץ? הרשת אינה מקבלת את מקדמי הערוץ כקלט, אבל ה־Zero-Forcing שלפניה משתמש בהם. איני טוען שהמערכת עיוורת, אלא שהמיפוי הנלמד אינו דורש מידע מפורש על הערוץ בכל בלוק.</p>
<p dir="rtl">המסר המרכזי: ViterbiNet משלב למידה בתוך גילוי רצפים קלאסי; העבודה בוחנת אם ממסר נלמד קטן, מבוסס חלון וללא Trellis, יכול להשיג יחס יעיל בין BER למורכבות במערכת דו־הופית.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">‎1. What is new, if ViterbiNet also uses different architectures? Not the architectures but the system and metric: a learned relay in a two-hop link, judged by destination BER, with no trellis. The contribution is a systematic performance–complexity evaluation, not a new learning principle.‎</p>
<p dir="ltr">‎2. Why no ViterbiNet baseline? Outside the declared scope (window-based relays vs model-based detectors). It is a natural next baseline; adapting it to the relay is future work.‎</p>
<p dir="ltr">‎3. Can ViterbiNet run at a relay? In principle yes, given a forwarding rule, power normalization and destination evaluation. This study tests a simpler trellis-free alternative.‎</p>
<p dir="ltr">‎4. Is your approach better? Potentially simpler and cheaper, but with no direct comparison I claim no demonstrated advantage in BER or complexity.‎</p>
<p dir="ltr">‎5. Why does the relay position matter? The output is power-normalized and crosses a second noisy hop, so amplitude, not only sign, affects the destination. Even for DF, P = P1(1−P2) + (1−P1)P2.‎</p>
<p dir="ltr">‎6. Why MSE? Regression to the BPSK symbol; it does not directly minimize destination BER. No end-to-end training; training through hop 2 is future work.‎</p>
<p dir="ltr">‎7. Why scalar MAP? To separate a better per-sample rule from temporal context; a reference between DF and Viterbi, not a perfect isolation.‎</p>
<p dir="ltr">‎8. Is equal parameter count enough? No; parameters, multiplications per symbol and decision delay are reported separately.‎</p>
<p dir="ltr">‎9. Is the relay channel-blind? The network gets no channel coefficients, but the ZF front end uses them. I claim only that the learned mapping needs no explicit per-block channel information.‎</p>
<p dir="ltr">‎Key message: ViterbiNet puts learning inside classical sequence detection; this thesis asks whether a small trellis-free window relay gives a good BER–complexity trade-off in a two-hop link.‎</p>

## 21. Closest prior work: ViterbiNet keeps the trellis, the relays here have none

<p dir="rtl">רקע מחקרי והשוואה ל-ViterbiNet</p>

<p dir="rtl">עבודת המחקר הקודמת הקרובה ביותר מבחינה רעיונית למחקר הנוכחי היא ViterbiNet.</p>

<p dir="rtl">ViterbiNet הוא מקלט לגילוי רצפים (Sequence Detection), המשמר את הרקורסיה של אלגוריתם Viterbi, אך לומד מתוך הנתונים את פונקציות הנראות (Likelihoods) המשמשות בתהליך הגילוי. גישה זו מאפשרת להתמודד עם אי-ודאות במודל הערוץ, אך עדיין כרוכה במורכבות החישובית של מבנה הסריג (Trellis).</p>

<p dir="rtl">עבודת המחקר הנוכחית שונה מגישה זו בשני היבטים מרכזיים.</p>

<p dir="rtl">ראשית, הרכיב הנלמד ממוקם בתחנת ממסר ולא במקלט הסופי. הפלט שלו עובר נרמול הספק ומשודר דרך ערוץ תקשורת נוסף המכיל רעש. לכן, מדד הביצועים המרכזי הוא ה-BER ביעד, ולא שיעור השגיאות בממסר עצמו.</p>

<p dir="rtl">שנית, הממסרים הנלמדים במחקר הנוכחי אינם משתמשים במבנה Trellis, אלא מבוססים על מיפוי ישיר באמצעות חלונות של דגימות (Sliding-Window Mapping).</p>

<p dir="rtl">תרומת המחקר אינה הצגת עיקרון למידה חדש, אלא השוואה שיטתית ואמפירית בין משפחות שונות של ארכיטקטורות, תחת תקציבי פרמטרים מוגדרים, תוך בחינת היחס בין ביצועי ה-BER לבין המורכבות החישובית.</p>

<p dir="rtl">המורכבות נבחנת באמצעות שני מדדים: השהיית ההחלטה (Decision Delay) ומספר פעולות הכפל לכל סימבול (Multiplications per Symbol).</p>

<p dir="rtl">בנוסף, בערוץ עם ISI נבחן ממסר MAP סקלרי, המאפשר להבחין בין השיפור המתקבל משימוש בכלל החלטה טוב יותר עבור כל דגימה בנפרד, לבין השיפור המתקבל מניצול המידע הזמני שבדגימות השכנות.</p>

<p dir="ltr">Related Work – ViterbiNet – English</p>
<p dir="ltr">The closest prior work in terms of its underlying concept is ViterbiNet.</p>

<p dir="ltr">ViterbiNet is a receiver for sequence detection that retains the Viterbi recursion while learning the likelihood functions used in the detection process from data. This allows it to cope with channel uncertainty, while retaining the computational cost associated with the trellis.</p>

<p dir="ltr">The present study differs from this approach in two main respects.</p>

<p dir="ltr">First, the learned component operates at a relay rather than at the final receiver. Its output is power-normalized and transmitted over a second noisy channel. Therefore, the primary performance metric is the BER at the destination rather than the relay&#x27;s own error rate.</p>

<p dir="ltr">Second, the learned relays investigated in this study do not use a trellis. Instead, they implement direct sliding-window mappings.</p>

<p dir="ltr">The contribution is not the introduction of a new learning principle, but rather a systematic empirical comparison of different architecture families under specified parameter budgets, examining the trade-off between BER performance and computational complexity.</p>

<p dir="ltr">Complexity is characterized using decision delay and the number of multiplications per symbol.</p>

<p dir="ltr">Furthermore, on the ISI channel, a scalar MAP relay is evaluated to distinguish the benefits of an improved per-sample decision rule from those obtained by exploiting temporal context.</p>

## 22. Exploiting temporal context eliminates the error floor, but a performance gap relative to MLSE remains.

<p dir="rtl">המסר המרכזי להגנה-</p>
<p dir="rtl">DF משתמש בכלל החלטה פשוט, Scalar MAP משפר את כלל ההחלטה ללא זיכרון, MLP מנצל הקשר זמני באמצעות חלון דגימות, ואילו MLSE מבצע גילוי רצפים המבוסס על מודל הערוץ. ההשוואה מאפשרת להבחין בין התרומה של שיפור כלל ההחלטה לבין התרומה של ניצול זיכרון הערוץ.</p>

<p dir="rtl">חשוב: היעדר צורך במקדמי הערוץ בזמן השימוש אינו שקול ליכולת הכללה לערוץ שלא נכלל באימון.</p>

<p dir="rtl">ערוץ בעל זיכרון – Channel with Memory (ISI)</p>
<p dir="rtl">כעת נבחן ערוץ בעל זיכרון, הכולל הפרעה בין סימבולים (ISI), וממומש באמצעות מסנן קבוע בעל שלושה מקדמים בתוספת רעש גאוסי לבן.</p>

<p dir="rtl">כדי להבין מדוע AF ו-DF נכשלים בתרחיש זה, נסתכל על מקדמי הערוץ. סכום שני המקדמים המפריעים הוא 0.910, והוא גדול מהמקדם של הסימבול הנוכחי, שערכו 0.758.</p>

<p dir="rtl">כאשר שני הסימבולים המפריעים בעלי סימן הפוך לסימבול הנוכחי, מתקבלת החלטה שגויה גם בהיעדר רעש. מצב זה מתרחש באחד מתוך ארבעה צירופי סימנים אפשריים, ולכן מתקבלת רצפת שגיאות (Error Floor) של 25% עבור AF ו-DF עם סף החלטה אפס.</p>

<p dir="rtl">לעומת זאת, ממסר MLP בעל 170 פרמטרים מצליח להתגבר על רצפת השגיאות. ב-8 dB הוא משיג BER של 0.0065, וב-16 dB ביצועיו אומתו עד ל-BER של \(1.2\times10^{-7}\).</p>

<p dir="rtl">עם זאת, גלאי Viterbi המבצע MLSE ומכיר את מקדמי הערוץ האמיתיים עדיין משיג ביצועים טובים יותר. הפער גדל ככל שדרישת ה-BER מחמירה: מ-0.26 dB עבור BER של \(10^{-1}\), ועד 2.53 dB עבור BER של \(10^{-4}\).</p>

<p dir="rtl">שתי הסתייגויות חשובות: ראשית, ה-MLP אומן על אותו מסנן ISI ששימש בבדיקה. שנית, גם ממסר Scalar MAP, שאינו משתמש בחלון דגימות, מצליח לרדת מתחת לרצפת השגיאות, אך נשאר משמעותית מאחורי ה-MLP.</p>

<p dir="rtl">המסקנה היא שעיקר השיפור נובע מניצול ההקשר הזמני באמצעות חלון הדגימות, ולא רק משיפור כלל ההחלטה.</p>

<p dir="ltr">Channel with Memory (ISI) – English</p>
<p dir="ltr">This channel introduces inter-symbol interference through a fixed three-tap filter followed by white Gaussian noise.</p>

<p dir="ltr">The combined interfering taps, 0.910, exceed the desired symbol coefficient of 0.758. When both interfering symbols have the opposite sign to the current symbol, the decision is reversed even without noise. This occurs in one out of four sign combinations, resulting in an exact error floor of 25% for AF and zero-threshold DF.</p>

<p dir="ltr">A 170-parameter MLP overcomes this floor, achieving a BER of 0.0065 at 8 dB and validated performance down to \(1.2\times10^{-7}\) at 16 dB.</p>

<p dir="ltr">However, Viterbi-based MLSE with knowledge of the true channel coefficients remains ahead. The SNR penalty increases from 0.26 dB at a target BER of \(10^{-1}\) to 2.53 dB at \(10^{-4}\).</p>

<p dir="ltr">Two important caveats: the MLP was trained on exactly the same ISI filter used for testing, and scalar MAP, without a sample window, also breaks the floor but remains substantially behind the MLP.</p>

<p dir="ltr">The main finding is that exploiting temporal context through the sample window is the primary contributor to the improvement.</p>

<p dir="rtl">שאלות אפשריות של הבוחנים</p>
<p dir="rtl">1. מדוע רצפת השגיאות היא בדיוק 25%?</p>

<p dir="rtl">כאשר שני הסימבולים המפריעים הפוכים בסימנם לסימבול הרצוי, מתקבל:</p>
<p dir="ltr">\[</p>
<p dir="ltr">0.758-0.910=-0.152</p>
<p dir="ltr">\]</p>

<p dir="rtl">ההסתברות לכך, עבור סימבולי BPSK בלתי תלויים ושווי הסתברות, היא \(0.5^2=0.25\).</p>

<p dir="rtl">2. מדוע Scalar MAP מצליח לרדת מתחת לרצפת השגיאות?</p>

<p dir="rtl">Scalar MAP משתמש במודל הסטטיסטי של הערוץ כדי לקבל החלטה טובה יותר על סמך הדגימה הנוכחית. עם זאת, הוא אינו מנצל מידע מהדגימות השכנות.</p>

<p dir="rtl">3. אם Viterbi טוב יותר, מהי התרומה של ה-MLP?</p>

<p dir="rtl">המטרה אינה להוכיח עדיפות על MLSE, אלא לבחון את הפשרה בין ביצועים, מורכבות חישובית והידע הנדרש על הערוץ. ה-MLP מתגבר על רצפת השגיאות באמצעות 170 פרמטרים בלבד וללא Trellis.</p>

<p dir="rtl">4. האם ה-MLP מכליל לערוצים שאינם מוכרים לו?</p>

<p dir="rtl">הניסוי אינו מוכיח זאת, משום שהרשת אומנה ונבדקה על אותו מסנן. מקדמי הערוץ אינם ניתנים לרשת בזמן השימוש, אך מאפייני הערוץ נלמדו במהלך האימון.</p>

<p dir="rtl">5. האם ViterbiNet יכול להשיג ביצועים טובים יותר?</p>

<p dir="rtl">ייתכן. הוא משלב למידה עם גילוי רצפים באמצעות Trellis, ולכן הוא בסיס טבעי להשוואה עתידית. ללא ניסוי ישיר, לא ניתן לקבוע את ביצועיו ביחס ל-MLP.</p>

<p dir="rtl">6. מה משמעות הסימונים החלולים בגרף?</p>

<p dir="rtl">נקודות שבהן לא נצפו שגיאות. הן מייצגות חסם עליון נומינלי ל-BER לפי כלל \(3/N\), ולא BER השווה לאפס.</p>

<p dir="rtl">7. האם התוצאות תומכות בהשערה 5?</p>

<p dir="rtl">כן, ביחס ל-AF ול-DF. עם זאת, נותר פער מול MLSE, והאימון על אותו מסנן מגביל את המסקנות בנוגע להכללה לערוצים חדשים.</p>

## 23. Linear MMSE trails; sequence models do not help

<p dir="rtl">עברית:</p>
<p dir="rtl">כדי לבחון את יתרונו של הממסר הנלמד בצורה מעמיקה יותר, הרחבתי את ההשוואה גם לשיטות קלאסיות מתקדמות יותר.</p>

<p dir="rtl">בגרף משמאל מוצגת השוואה מול אקולייזר ליניארי מסוג MMSE, בעל עד 11 מקדמים, המקבל מידע מדויק על מקדמי הערוץ. הממסר הנלמד משיג יתרון של 1.8–2.3 dB. תוצאה זו מבוססת על ההרצה הטובה ביותר מבין שלוש הרצות, ולכן היא מעט אופטימית. בהרצה החציונית היתרון הוא 1.4–2.3 dB.</p>

<p dir="rtl">בגרף מימין מוצגת השוואה בין הארכיטקטורות הנלמדות תחת תקציב של כ-3,000 פרמטרים. ה-MLP משיג את הביצועים הטובים ביותר בכל שלושת הערוצים שנבחנו.</p>

<p dir="rtl">עם זאת, לא ניתן לקבוע דירוג חד-משמעי בין שלושת מודלי הרצף, וממסרי ה-Mamba המפושטים מנצלים רק שש מתוך 11 הדגימות בחלון. לכן, איני מסיק שהארכיטקטורה אינה חשובה, אלא שבמסגרת המימושים שנבחנו בעבודת המחקר, אף אחד ממודלי הרצף לא עקף את ה-MLP.</p>

<p dir="rtl">המסקנה היא שבערוצי ה-ISI שנבחנו, MLSE המותאם למודל הערוץ משיג את הביצועים הטובים ביותר, אחריו הממסר הנלמד, ולבסוף האקולייזר הליניארי מסוג MMSE.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">To further assess the benefits of the learned relay, I extended the comparison to stronger classical baselines.</p>

<p dir="ltr">On the left is a linear MMSE equalizer with up to eleven taps and perfect knowledge of the channel coefficients. The learned relay outperforms it by 1.8–2.3 dB. This is based on the best of three training runs and is therefore slightly optimistic. With the median run, the gain is 1.4–2.3 dB.</p>

<p dir="ltr">On the right, the learned architectures are compared under a similar budget of approximately 3,000 parameters. The MLP achieves the best performance across all three evaluated channels.</p>

<p dir="ltr">However, no definitive ranking was established among the three sequence models, and the simplified Mamba implementations use only six of the eleven samples. I therefore do not claim that architecture is irrelevant, only that none of the evaluated sequence models outperformed the MLP.</p>

<p dir="ltr">The performance ordering on the evaluated ISI channels is matched MLSE, followed by the learned relay, and then the best linear MMSE equalizer.</p>

<p dir="rtl">שאלות אפשריות של הבוחנים:</p>
<p dir="rtl">מדוע ה-MLP עוקף את ה-MMSE?</p>
<p dir="rtl">ה-MMSE הליניארי מוגבל למיפוי ליניארי. ה-MLP יכול ללמוד מיפוי לא-ליניארי המנצל את המידע הזמני ואת המבנה הדיסקרטי של הסימבולים. זהו הסבר אפשרי, ולא מנגנון שבודד בניסוי.</p>

<p dir="rtl">האם ההשוואה הוגנת?</p>
<p dir="rtl">ה-MMSE מקבל את מקדמי הערוץ המדויקים. ה-MLP אינו מקבל אותם כקלט בזמן השימוש, אך אומן על אותו ערוץ, ולכן מאפייניו עשויים להיות מגולמים במשקולות הרשת.</p>

<p dir="rtl">מדוע ה-MLP עדיף על מודלי הרצף?</p>
<p dir="rtl">ייתכן שזיכרון הערוץ הקצר אינו מצדיק ארכיטקטורה מורכבת. עם זאת, קיימים הבדלים בהגדרות האימון, בארכיטקטורות ובאורך ההקשר הזמני המנוצל בפועל. השפעתם לא בודדה.</p>

<p dir="rtl">מדוע מוצגת ההרצה הטובה ביותר?</p>
<p dir="rtl">היא מדגימה את הביצועים שניתן להשיג תחת תקציב האימון שנקבע. כדי לסייג את האופטימיות הכרוכה בבחירתה, דווח גם היתרון בהרצה החציונית.</p>

<p dir="rtl">האם למידה עדיפה על שיטות קלאסיות?</p>
<p dir="rtl">לא באופן כללי. MLSE עדיין משיג ביצועים עדיפים. היתרון שהודגם הוא ביחס לאקולייזר ליניארי ובתנאי הניסוי שנבחנו.</p>

<p dir="rtl">האם תקציב פרמטרים זהה מבטיח השוואה הוגנת?</p>
<p dir="rtl">לא בהכרח. מספר פרמטרים דומה אינו מבטיח מורכבות חישובית זהה או ניצול של אותו מידע זמני.</p>

<p dir="ltr">Possible examiner questions:</p>
<p dir="ltr">Why does the MLP outperform linear MMSE?</p>
<p dir="ltr">The MLP can learn nonlinear mappings and exploit the discrete symbol structure. This is a plausible explanation, not an experimentally isolated mechanism.</p>

<p dir="ltr">Is the comparison fair?</p>
<p dir="ltr">MMSE receives the exact channel coefficients. The MLP does not receive them at inference, but was trained on the same channel.</p>

<p dir="ltr">Why does the MLP outperform the sequence models?</p>
<p dir="ltr">Short channel memory may not justify complex architectures. However, architecture, training settings and effective context differ.</p>

<p dir="ltr">Why report the best run?</p>
<p dir="ltr">It demonstrates achievable performance. The median result is also reported to address selection optimism.</p>

<p dir="ltr">Does learning outperform classical detection?</p>
<p dir="ltr">Not generally. Matched MLSE remains superior.</p>

<p dir="ltr">Does equal parameter count imply equal complexity?</p>
<p dir="ltr">No. Computational cost and effective temporal context may differ.</p>

<p dir="rtl">מסר מרכזי:</p>
<p dir="rtl">הממסר הנלמד מצמצם את פער הביצועים שבין אקוליזציה ליניארית לגילוי רצפים באמצעות MLSE, כאשר דווקא ה-MLP הפשוט מוביל מבין הארכיטקטורות הנלמדות.</p>

## 24. The ordering reverses only when pilots run out

<p dir="rtl">מסר המרכזי להגנה: היתרון של ה-MLP מופיע כאשר הידע הזמין לגלאי הקלאסי מוגבל. כאשר שערוך הערוץ משתפר, הגלאי הקלאסי חוזר להוביל. כדאי להדגיש בשקף זה את ההבחנה בין ידע שנרכש מראש במהלך האימון לבין ידע הנרכש בזמן התקשורת באמצעות פיילוטים.</p>

<p dir="rtl">ערוץ עם ידע חלקי על הערוץ – עברית</p>
<p dir="rtl">בתרחיש זה, מקדמי הערוץ אינם ידועים למקלט הקלאסי, ולכן עליו לשערך אותם באמצעות פיילוטים (Pilots), כלומר סימבולים הידועים מראש למקלט. לעומת זאת, ה-MLP אינו משתמש בפיילוטים כלל בזמן הבדיקה.</p>

<p dir="rtl">הגרף מציג את ה-BER ביעד ברמת SNR של 10 dB, כתלות במספר הפיילוטים בכל בלוק.</p>

<p dir="rtl">כאשר משתמשים ב-20 פיילוטים או יותר, שערוך הערוץ בשיטת Least Squares, ולאחריו גילוי באמצעות Viterbi, משיג ביצועים טובים יותר מה-MLP.</p>

<p dir="rtl">כאשר משתמשים ב-10 פיילוטים, לא נמצא הבדל מובהק בין שתי הגישות. כאשר מספר הפיילוטים יורד לחמישה בלבד, ה-BER של הגלאי הקלאסי עולה ל-0.1235, וה-MLP משיג ביצועים טובים יותר.</p>

<p dir="rtl">עבודת המחקר אינה מפרידה בין השפעת שגיאת השערוך לבין השפעת אי-ההתאמה של מודל הערוץ (Model Mismatch).</p>

<p dir="rtl">בנוסף, בהיעדר פיילוטים, ה-MLP הושווה ל-CMA, שהוא אלגוריתם אקוליזציה עיוורת (Blind Equalization). ה-MLP השיג ביצועים טובים יותר בתחום שבין 0 ל-12 dB. מ-14 dB ומעלה לא נמצא הבדל מובהק.</p>

<p dir="rtl">חשוב להדגיש שלוש מגבלות:</p>
<p dir="rtl">• ההשוואה כתלות במספר הפיילוטים בוצעה ברמת SNR אחת ובאמצעות שיטת שערוך אחת.</p>
<p dir="rtl">• הגלאי הקלאסי מניח מודל ערוץ ליניארי, בעוד שהערוץ בפועל כולל עיוות לא-ליניארי.</p>
<p dir="rtl">• ה-MLP אינו משתמש בפיילוטים בזמן הבדיקה, אך רכש במהלך האימון ידע על משפחת הערוצים.</p>
<p dir="rtl">המסקנה: הממסר הנלמד עשוי להוות חלופה יעילה כאשר המידע הזמין לשערוך הערוץ מוגבל, אך אין בכך הוכחה ליתרון כללי על פני גלאים מבוססי מודל.</p>

<p dir="ltr">Channel with Limited Channel Knowledge – English</p>
<p dir="ltr">In this scenario, the channel coefficients are unknown to the classical receiver and must be estimated using pilots, which are symbols known in advance. In contrast, the MLP does not use pilots during testing.</p>

<p dir="ltr">The figure presents the destination BER at an SNR of 10 dB as a function of the number of pilots per block.</p>

<p dir="ltr">With 20 or more pilots, least-squares channel estimation followed by Viterbi detection outperforms the MLP.</p>

<p dir="ltr">With 10 pilots, no statistically significant difference is established. With only five pilots, the BER of the classical detector increases to 0.1235, and the MLP performs better.</p>

<p dir="ltr">The thesis does not distinguish between the effects of channel estimation errors and model mismatch.</p>

<p dir="ltr">Without pilots, the MLP is compared with CMA, a blind equalization algorithm. The MLP outperforms CMA from 0 to 12 dB. From 14 dB onwards, no statistically significant difference is established.</p>

<p dir="ltr">Three important limitations should be highlighted. The pilot-based comparison considers only one SNR level and one channel estimator. The classical detector assumes a linear channel model, whereas the actual channel includes nonlinear distortion. Finally, although the MLP requires no pilots during testing, it acquires knowledge of the channel family during training.</p>

<p dir="ltr">The conclusion is that a learned relay may provide an effective alternative when channel estimation resources are limited, without establishing general superiority over model-based detectors.</p>

<!-- section: Cost and coding -->

## 25. Cost and coding

<p dir="rtl">מחקרים משלימים – Supplementary Studies</p>
<p dir="rtl">כעת נעבור לשני מחקרים משלימים במסגרת עבודת המחקר.</p>

<p dir="rtl">המחקר הראשון בוחן את היחס בין ביצועי הממסרים לבין המורכבות החישובית שלהם, באמצעות שני מדדים: מספר פעולות הכפל לכל סימבול והשהיית ההחלטה.</p>

<p dir="rtl">המחקר השני בוחן כיצד משתנים ביצועי הממסרים כאשר מערכת התקשורת כוללת קוד לתיקון שגיאות, וכאשר הממסר עצמו מבצע פענוח של הקוד.</p>

<p dir="rtl">שני המחקרים קשורים ליעד המחקר השני, העוסק בהערכת ביצועי הממסרים תחת מגבלות מעשיות של מורכבות חישובית והשהיה.</p>

<p dir="ltr">Supplementary Studies – English</p>
<p dir="ltr">We now move to two supplementary studies.</p>

<p dir="ltr">The first examines the trade-off between relay performance and computational complexity, using two metrics: multiplications per symbol and decision delay.</p>

<p dir="ltr">The second investigates how relay performance changes when an error-correcting code is introduced and the relay itself performs channel decoding.</p>

<p dir="ltr">Both studies address the second research objective: evaluating relay performance under practical constraints on computational complexity and delay.</p>

<p dir="rtl">משפט מעבר לשקף הבא:</p>

<p dir="rtl">עד כה התמקדנו בעיקר בביצועי ה-BER. כעת נבחן מהי העלות הנדרשת להשגת ביצועים אלה, והאם היתרונות שנצפו נשמרים גם במערכת תקשורת הכוללת קידוד</p>

## 26. Done efficiently, MLSE is cheaper up to six taps

<p dir="rtl">מורכבות חישובית והשהיית החלטה – עברית</p>
<p dir="rtl">בניסוי זה נבחנת מערכת QPSK מקודדת בערוץ בעל זיכרון (ISI), הכוללת קוד קונבולוציוני בקצב 1/2. בניגוד להשוואה הבסיסית, נבחרה ארכיטקטורת MLP המבצעת סיווג משותף לאחת מארבע נקודות הקונסטלציה של QPSK, במקום שערוך נפרד של הרכיב הממשי והרכיב המדומה. זוהי בחירה תכנונית המאפשרת ממשק שידור המבוסס על החלטות קשיחות, בדומה ל-MLSE.</p>

<p dir="rtl">הרשת מקבלת חלון של 11 סימבולים, כלומר 22 ערכי קלט ממשיים, וכוללת שמונה נוירונים בשכבה הנסתרת וארבעה נוירוני יציאה. בסך הכול, 220 פרמטרים, מתוכם 208 משקולות ו-12 איברי Bias. לכן, הרשת דורשת 208 פעולות כפל לכל סימבול.</p>

<p dir="rtl">כאשר מקדמי הערוץ ממשיים, ניתן לפרק את גלאי Viterbi לשני גלאים בינאריים נפרדים, עבור הרכיב הממשי והרכיב המדומה, ללא פגיעה בביצועי הגילוי. נכונות הפירוק אומתה באמצעות 264,000 סימבולים.</p>

<p dir="rtl">מספר פעולות הכפל לאחר הפירוק הוא \(2^{L+1}\), כאשר \(L\) הוא מספר מקדמי הערוץ. כלומר, 16 פעולות כפל בשלושה מקדמים, 64 בחמישה ו-256 בשבעה.</p>

<p dir="rtl">עלות ה-Trellis גדלה פי שניים עם כל מקדם ערוץ נוסף, בעוד שעלות ה-MLP נשארת קבועה עבור הארכיטקטורה שנבחרה. לכן, עד שישה מקדמים, Viterbi דורש פחות פעולות כפל, ונקודת המעבר התאורטית היא 6.70 מקדמים.</p>

<p dir="rtl">גם בהשוואת השהיית ההחלטה, Viterbi משיג תוצאות טובות יותר. בהשהיה של שני סימבולים בלבד, הוא משיג BER נמוך יותר מכל ממסרי ה-MLP שנבחנו, כולל אלו הממתינים לחמישה או לעשרה סימבולים עתידיים.</p>

<p dir="rtl">חשוב להדגיש שמדובר בספירות אנליטיות של פעולות כפל ובהשהיית החלטה מבנית, ולא במדידות זמן ריצה או חומרה. בנוסף, ה-MLP אומן מחדש עבור כל אורך ערוץ שנבחן.</p>

<p dir="rtl">לכן, לא הוכח יתרון לממסר הנלמד מבחינת זמן העיבוד בפועל (Latency).</p>

<p dir="ltr">Computational Complexity and Decision Delay – English</p>
<p dir="ltr">This experiment considers a coded QPSK system over an ISI channel, using a rate-1/2 convolutional code. Unlike the canonical comparison, the MLP performs joint classification over the four QPSK constellation points rather than estimating the real and imaginary components separately. This design choice provides a hard-output forwarding interface comparable to MLSE.</p>

<p dir="ltr">The network uses an eleven-symbol window, corresponding to 22 real-valued inputs, eight hidden units, and four outputs. It contains 220 trainable parameters: 208 weights and 12 biases, resulting in 208 multiplications per symbol.</p>

<p dir="ltr">With real channel taps, Viterbi MLSE can be exactly factorized into two binary detectors operating separately on the in-phase and quadrature components. This factorization was verified on 264,000 symbols.</p>

<p dir="ltr">The resulting multiplication count is \(2^{L+1}\), giving 16 multiplications for three taps, 64 for five, and 256 for seven.</p>

<p dir="ltr">The factorized trellis cost doubles with each additional tap, whereas the cost of the selected MLP architecture remains fixed. MLSE therefore requires fewer multiplications up to six taps, with an arithmetic crossover at 6.70 taps.</p>

<p dir="ltr">The decision-delay comparison also favours MLSE. With a delay of only two symbols, it achieves a lower BER than all evaluated window-based MLPs, including those waiting for five or ten future symbols.</p>

<p dir="ltr">These are analytical multiplication counts and structural decision delays, not runtime or hardware measurements. Furthermore, the MLP was retrained for each evaluated channel length.</p>

<p dir="ltr">Therefore, no practical latency advantage was demonstrated for the learned relay.</p>

## 27. With matched metrics, decoding at the relay wins

<p dir="rtl">השפעת הקידוד ומטריקת הפענוח – עברית</p>
<p dir="rtl">במחקר המשלים העוסק בקידוד לתיקון שגיאות, חשוב לי להציג תיקון שבוצע בתהליך הפענוח המקורי.</p>

<p dir="rtl">במימוש המקורי, מפענח Viterbi השתמש במטריקת מרחק אוקלידי ללא שקלול אמינות הסימבולים. תחת מטריקה זו, הממסר הנלמד הציג יתרון ברמות SNR גבוהות.</p>

<p dir="rtl">אולם לאחר פעולת ה-Zero-Forcing, הספק הרעש אינו זהה בכל הסימבולים. סימבול שעבר דעיכה עמוקה (Deep Fade) מכיל רעש מוגבר, ולכן הוא פחות אמין.</p>

<p dir="rtl">המפענח המותאם למודל הערוץ (Matched Decoder) מביא בחשבון את אמינות הסימבולים באמצעות שקלול מטריקת הפענוח בהתאם להספק הערוץ, \(|h|^2\).</p>

<p dir="rtl">לאחר תיקון מטריקת הפענוח, התמונה מתהפכת: ממסר Block-DF, המבצע פענוח וקידוד מחדש, משיג BER נמוך יותר משתי גרסאות ה-MLP בכל הרצה ובכל רמת SNR שנבדקה.</p>

<p dir="rtl">ב-20 dB התקבלו שלוש שגיאות ביט בלבד עבור Block-DF, לעומת 2,667 שגיאות עבור אחת מגרסאות ה-MLP, מתוך שלושה מיליון ביטים.</p>

<p dir="rtl">שתי הסתייגויות חשובות: ההרצות החוזרות כללו רק את גרסאות הפלט הקשיח והרך של ה-MLP, ולא את ממסר ה-Mamba המקודד. בנוסף, קיים הבדל במידע הזמין לשיטות: המפענח המותאם משתמש במידע על משרעת הערוץ לצורך שקלול האמינות, בעוד שהממסרים הנלמדים אינם מקבלים מידע זה במפורש.</p>

<p dir="rtl">המסקנה המרכזית היא שהיתרון שנצפה קודם לכן לממסר הנלמד ברמות SNR גבוהות אינו נשמר כאשר משתמשים במטריקת פענוח מותאמת.</p>

<p dir="ltr">Coded Relaying and Matched Decoder Metrics – English</p>
<p dir="ltr">In the supplementary coded study, there is an important correction to the original decoding procedure.</p>

<p dir="ltr">The original Viterbi decoders used an unweighted Euclidean distance metric. Under this metric, the learned relay appeared to perform better at high SNR.</p>

<p dir="ltr">However, after zero-forcing, the noise variance differs across symbols. A symbol affected by a deep fade is less reliable because its noise is amplified. The matched decoder accounts for this by weighting the decoding metric according to the channel power, \(|h|^2\).</p>

<p dir="ltr">With matched decoder metrics, the picture reverses. Block-DF outperforms both MLP read-outs in all 30 paired trials at every tested SNR.</p>

<p dir="ltr">At 20 dB, Block-DF makes only three bit errors, compared with 2,667 for the better MLP read-out, out of three million information bits.</p>

<p dir="ltr">There are two important qualifications. Only the hard and soft MLP read-outs were reevaluated, not the coded Mamba relay. Furthermore, the matched relay decoder uses channel magnitude information that the learned relays do not explicitly receive.</p>

<p dir="ltr">The previously observed high-SNR advantage of the learned MLP does not survive the use of matched decoder metrics.</p>

## 28. Matched metrics: likely examiner questions

<p dir="rtl">שאלות אפשריות של הבוחנים – מטריקה מותאמת בממסור מקודד</p>
<p dir="rtl">1. מדוע Zero-Forcing משנה את שונות הרעש? ‎y = hx + n‎, ולאחר החלוקה ‎ỹ = y/h = x + n/h‎. אם הספק הרעש המקורי הוא ‎σn²‎, לאחר החלוקה הוא ‎σn²/|h|²‎: ככל שמשרעת הערוץ קטנה יותר, הרעש חזק יותר.</p>
<p dir="rtl">2. מה ההבדל בין המטריקות? המקורית ‎|ỹ − x|²‎, והמותאמת ‎|h|²·|ỹ − x|²‎, השקולה ל־‎|y − hx|²‎. היא נותנת משקל גבוה לתצפיות אמינות ונמוך לתצפיות רועשות.</p>
<p dir="rtl">3. האם התיקון בוצע רק ביעד? לא. לפי סעיף 5.5.1 הוא בוצע גם במפענח הקלאסי בממסר וגם ביעד: בממסר ‎|h1|²‎, ביעד ‎|h2|²‎, ועבור AF השונות המצטברת של שני ההופים.</p>
<p dir="rtl">4. האם הרשתות אומנו מחדש? לא. שתי גרסאות הפלט של ה־MLP בעל 756 הפרמטרים משתמשות באותן משקולות; השתנו מטריקות הפענוח, לא האימון.</p>
<p dir="rtl">5. מה ההבדל בין Hard MLP ל־Soft MLP? בפלט הקשיח נבחר הסימבול בעל ההסתברות הגבוהה ביותר, ‎s at argmax pk‎; בפלט הרך משודר הממוצע המשוקלל ‎Σ pk·sk‎ על ארבע נקודות הקונסטלציה. אותה רשת מאומנת.</p>
<p dir="rtl">6. מה גודל היתרון ב־20 dB? Matched Block-DF: שלוש שגיאות ביט, ‎BER = 10⁻⁶‎. Soft MLP, התוצאה הטובה מבין גרסאות ה־MLP: 2,667 שגיאות, ‎BER = 8.89×10⁻⁴‎. ה־BER של Block-DF נמוך פי 889.</p>
<p dir="rtl">7. האם ההשוואה הוגנת? יש אי־סימטריה במידע: המפענח הקלאסי מקבל את משרעת הערוץ, והרשת אינה מקבלת אותה במפורש. השוואה מול MLP שמקבל גם את אמינות התצפיות היא כיוון טבעי למחקר עתידי.</p>
<p dir="rtl">8. מדוע השקלול אינו משפר בהכרח את ה־MLP? השקלול ביעד מביא בחשבון רק את אמינות ההופ השני, לא את ההסתברות שהממסר שידר סימבול שגוי, ולכן ייתכן שתינתן אמינות גבוהה לסימבול שגוי שעבר בהופ שני איכותי. זו פרשנות אפשרית מהעבודה; המנגנון לא בודד בניסוי.</p>
<p dir="rtl">9. האם גם Mamba נחות מ־Block-DF? לא ניתן להסיק זאת: ממסר ה־Mamba המקודד לא נבדק מחדש עם המטריקות המותאמות.</p>
<p dir="rtl">לדיוק: התיקון בממסר וביעד; 2,667 השגיאות הן של Soft MLP עם מטריקת יעד לא־משוקללת; 30 ניסויים מזווגים בכל אחת משש רמות SNR; המטריקה המשוקללת ביעד מותאמת להופ השני בלבד. מקור: סעיף 5.5.1, עמ&#x27; 55–57, טבלה 5.4.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">‎1. Why does ZF change the noise variance? y = hx + n; after ZF, ỹ = y/h = x + n/h, so noise power σn² becomes σn²/|h|²: the weaker the channel, the stronger the noise.‎</p>
<p dir="ltr">‎2. Which metric changed? Unweighted |ỹ − x|²; matched |h|²·|ỹ − x|², equal to |y − hx|². Reliable observations weigh more, noisy ones less.‎</p>
<p dir="ltr">‎3. Only at the destination? No (§5.5.1): the relay decoder uses |h1|², the destination |h2|², AF the end-to-end variance of both hops.‎</p>
<p dir="ltr">‎4. Retrained? No. Both read-outs of the 756-parameter MLP keep the same weights; only the decoding metrics changed.‎</p>
<p dir="ltr">‎5. Hard vs soft? Hard sends the most probable symbol, s at argmax pk; soft sends Σ pk·sk over the four points. Same network.‎</p>
<p dir="ltr">‎6. Gap at 20 dB? Matched block DF: 3 bit errors, BER 10⁻⁶. Soft MLP, the better MLP: 2,667 errors, BER 8.89×10⁻⁴. 889 times lower.‎</p>
<p dir="ltr">‎7. Fair? Information asymmetry: the classical decoder gets the channel magnitude, the network does not. An MLP also given reliability is future work.‎</p>
<p dir="ltr">‎8. Why doesn&#x27;t weighting help the MLP? It models hop 2 only, not a wrong relay symbol, which a strong hop 2 may then trust. An interpretation; the mechanism was not isolated.‎</p>
<p dir="ltr">‎9. Is coded Mamba inferior too? Not shown: it was not rerun with matched metrics.‎</p>

<!-- section: Conclusions -->

## 29. Conclusions

<p dir="rtl"><b>סיכום ומסקנות – עברית</b></p>

<p dir="rtl">לסיום, אתייחס לשלושה היבטים מרכזיים: באיזו מידה תוצאות הניסויים תמכו בהשערות המחקר, מהי התרומה המרכזית של עבודת המחקר, ומהן מגבלות המחקר וגבולות המסקנות שניתן להסיק מהתוצאות.</p>

<p dir="ltr"><b>Summary and Conclusions – English</b></p>

<p dir="ltr">Finally, I will address three main aspects: the extent to which the experimental results support the research hypotheses, the main contribution of this thesis, and the limitations and scope of the conclusions that can be drawn from the evidence.</p>

<p dir="rtl">זהו משפט מעבר קצר לחלק המסכם, ולכן אין צורך לפרט כאן את הממצאים עצמם. את הפירוט כדאי לשמור לשלושת השקפים הבאים.</p>

## 30. Two supported, two not, one supported within scope

<p dir="rtl"><b>סיכום השערות המחקר – עברית</b></p>

<p dir="rtl">שקף זה מסכם את תוצאות חמש השערות המחקר, כפי שמוצג בטבלה 8.1 בעבודת המחקר.</p>

<p dir="rtl"><b>השערה 1 נתמכה:</b> ברמות SNR של 0 עד 4 dB, חלק מהממסרים הנלמדים השיגו BER נמוך יותר ממימוש ה-AF שנבחן. עם זאת, מול AF קונבנציונלי, היתרון של ה-MLP הצטמצם ל-0.003 עד 0.007 בלבד, והממסרים מסוג Feedforward הציגו ביצועים קרובים לאלו של DF.</p>

<p dir="rtl"><b>השערה 2 נתמכה במובן של ביצועים שווים או טובים יותר:</b> החל מ-6 dB, ממסר DF השתווה בביצועיו לממסרים הנלמדים או עלה עליהם, ללא פרמטרים נלמדים. אף ממסר נלמד לא הציג יתרון מובהק על פניו.</p>

<p dir="rtl"><b>השערה 3 לא נתמכה:</b> לא נמצאה עלייה עקבית ב-BER עם הגדלת מספר הפרמטרים. בהיעדר מדידה של הפער בין ביצועי האימון לביצועי הבדיקה, לא ניתן לייחס את התוצאות להתאמת יתר (Overfitting).</p>

<p dir="rtl"><b>השערה 4 לא נתמכה:</b> תחת תקציב פרמטרים דומה, ההבדלים בין הארכיטקטורות נשמרו ב-SNR נמוך. ההתכנסות שנצפתה ב-SNR גבוה הייתה קטנה מהשונות בין הרצות אימון עם Seeds שונים.</p>

<p dir="rtl"><b>השערה 5, ההשערה המרכזית, נתמכה במסגרת התרחישים שנבחנו:</b> ממסר MLP קטן המבוסס על חלון דגימות הצליח לצמצם את הפגיעה בביצועים בערוצים מורכבים. עם זאת, MLSE בעל ידע מדויק על הערוץ המשיך להוביל. יתרון לממסר הנלמד נמצא כאשר המידע הזמין לגלאים הקלאסיים היה מוגבל, כפי שנצפה בניסויי הפיילוטים והאקוליזציה העיוורת.</p>

<p dir="rtl">חשוב להדגיש שכל ההשערות נשמרו כפי שנוסחו לפני ביצוע הניסויים, גם כאשר התוצאות לא תמכו בהן.</p>

<p dir="ltr"><b>Research Hypotheses – English</b></p>

<p dir="ltr">This slide summarizes the outcomes of the five research hypotheses, as presented in Table 8.1 of the thesis.</p>

<p dir="ltr"><b>Hypothesis 1 is supported.</b> Some learned relays outperform the implemented AF between 0 and 4 dB. However, the MLP&#x27;s advantage over conventional AF is only 0.003–0.007 in BER, and feedforward learned relays closely track DF.</p>

<p dir="ltr"><b>Hypothesis 2 is supported in the sense of matching or outperforming.</b> From 6 dB onwards, DF matches or outperforms all evaluated learned relays, with zero trainable parameters. No learned relay demonstrates a statistically significant advantage over DF.</p>

<p dir="ltr"><b>Hypothesis 3 is not supported.</b> No consistent increase in BER was observed as model capacity increased, and no training–test gap was measured to establish overfitting.</p>

<p dir="ltr"><b>Hypothesis 4 is not supported.</b> Architectural differences remain at low SNR under similar parameter budgets, while the apparent convergence at high SNR is smaller than the observed run-to-run variability.</p>

<p dir="ltr"><b>Hypothesis 5, the central hypothesis, is supported within the evaluated configurations.</b> A small window-based MLP mitigates performance degradation under challenging channel conditions. However, matched MLSE remains superior. The learned relay shows advantages when classical detectors have limited channel information, as observed in the pilot-budget and blind equalization experiments.</p>

<p dir="ltr">All five hypotheses were retained as originally formulated before the experiments, including those not supported by the results.</p>

<p dir="rtl"><b>שאלות אפשריות של הבוחנים</b></p>

<p dir="rtl"><b>1. האם אי-תמיכה בשתי השערות מעידה על כישלון המחקר?</b></p>

<p dir="rtl">לא. מטרת המחקר היא לבחון השערות באופן אמפירי. אי-התמיכה בהשערות 3 ו-4 היא ממצא מחקרי בפני עצמו.</p>

<p dir="rtl"><b>2. האם השערה 2 נתמכה במלואה?</b></p>

<p dir="rtl">לא במובן של עדיפות מוחלטת. DF משיג ביצועים טובים לפחות כמו הממסרים הנלמדים, אך לא בהכרח טובים יותר בכל נקודה.</p>

<p dir="rtl"><b>3. אם MLSE טוב יותר, מדוע השערה 5 נתמכת?</b></p>

<p dir="rtl">ההשערה אינה טוענת לעדיפות על MLSE בעל ידע מלא על הערוץ, אלא ליכולת לצמצם את הפגיעה בביצועים בתנאי ערוץ מורכבים. ההשוואה לגלאים מבוססי מודל מגדירה את גבולות היתרון.</p>

<p dir="rtl"><b>4. האם הוכח יתרון ייחודי ללמידה?</b></p>

<p dir="rtl">לא באופן כללי. חלק מהשיפור נובע מניצול ההקשר הזמני ומבחירת כלל החלטה מתאים יותר.</p>

<p dir="rtl"><b>5. האם ניתן להכליל את התוצאות לערוצים חדשים?</b></p>

<p dir="rtl">לא בהכרח. הממסרים אומנו על משפחות הערוצים שנבדקו. הכללה למשפחות ערוצים חדשות לא הוכחה.</p>

<p dir="rtl"><b>המסר המרכזי להגנה</b></p>

<p dir="rtl">עבודת המחקר אינה מוכיחה עדיפות גורפת של ממסרים נלמדים על פני ממסרים קלאסיים, אלא מזהה את התנאים שבהם הלמידה עשויה לספק יתרון ואת מגבלותיו מבחינת BER, ידע על הערוץ ומורכבות חישובית.</p>

<p dir="rtl"><b>דגש:</b> השערה 5 נתמכת במסגרת התרחישים שנבחנו בלבד. ההשוואה מול גלאים מבוססי מודל היא שמעניקה לממצא משמעות מחקרית ומבהירה את גבולותיו.</p>

## 31. What these results say about keeping the trellis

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

## 32. Bounded comparisons, not a general boundary

<p dir="rtl"><b>התרומה המרכזית של עבודת המחקר – עברית</b></p>

<p dir="rtl">מהי, אם כן, התרומה המרכזית של עבודת המחקר?</p>

<p dir="rtl">פרק 6 מציג סדרה של השוואות ניסוייות נפרדות, תחת תנאים ומגבלות מוגדרים, בין ממסרים נלמדים קטנים שאומנו על משפחות של ערוצים הכוללים עיוותים שונים, לבין גלאים מבוססי מודל העומדים לרשותם היקפים שונים של מידע על הערוץ.</p>

<p dir="rtl">כאשר מודל הערוץ ידוע, גלאי MLSE מותאם משיג ביצועים טובים יותר, ובניסוי ה-BPSK הפער גדל ככל שדרישת ה-BER מחמירה.</p>

<p dir="rtl">התמונה משתנה כאשר המידע הזמין לגלאי הקלאסי מוגבל. יתרון לממסר הנלמד התקבל בניסוי עם חמישה פיילוטים ב-10 dB, וכן בהשוואה למימוש ה-CMA שנבחן, בתחום שבין 0 ל-12 dB.</p>

<p dir="rtl">עם זאת, תוצאות אלו אינן מגדירות גבול כללי בין השיטות. גם הממסר הנלמד אינו פועל ללא ידע מוקדם, משום שמאפייני משפחת הערוצים נלמדו במהלך האימון.</p>

<p dir="rtl">העיקרון של שימוש בלמידה להתמודדות עם אי-ודאות בערוץ מוכר ממחקרים קודמים, ובהם ViterbiNet.</p>

<p dir="rtl"><b>התרומה של עבודת המחקר היא בחינה אמפירית שיטתית של עיקרון זה במערכת תקשורת דו-הופית, באמצעות ממסרים נלמדים ללא Trellis, בהשוואה לגלאים קלאסיים מבוססי מודל, תוך שימוש במבחנים סטטיסטיים מזווגים, חסמים סטטיסטיים, הרצות חוזרות וניתוח המורכבות החישובית והשהיית ההחלטה.</b></p>

<p dir="ltr"><b>Main Research Contribution – English</b></p>

<p dir="ltr">So, what exactly is the contribution of this thesis?</p>

<p dir="ltr">Chapter 6 presents a series of separate, bounded experimental comparisons between small learned relays trained on specified channel impairment families and model-based detectors operating with different levels of channel knowledge.</p>

<p dir="ltr">When the channel model is known, matched MLSE achieves better performance, and in the BPSK experiment, its advantage increases as the target BER becomes more demanding.</p>

<p dir="ltr">The ordering changes when the information available to the classical detector is limited: with five pilots at 10 dB, and against the evaluated CMA implementation from 0 to 12 dB.</p>

<p dir="ltr">These results do not establish a universal boundary between learned and classical approaches. Furthermore, the learned relay is not knowledge-free, since it acquires knowledge of the channel family during training.</p>

<p dir="ltr">The principle of using learning to address channel uncertainty is already established in prior work, including ViterbiNet.</p>

<p dir="ltr"><b>The contribution of this thesis is a systematic empirical evaluation of this principle in a two-hop communication system, using trellis-free learned relays, compared against classical model-based detectors, with paired statistical tests, statistical bounds, repeated experiments, and an analysis of computational complexity and decision delay.</b></p>

<p dir="rtl"><b>שאלות אפשריות של הבוחנים</b></p>

<p dir="rtl"><b>1. מהו החידוש ביחס ל-ViterbiNet?</b></p>

<p dir="rtl">החידוש אינו עצם השימוש בלמידה להתמודדות עם אי-ודאות בערוץ, אלא בחינת ממסרים נלמדים ללא Trellis במערכת דו-הופית, שבה מדד הביצועים הוא ה-BER ביעד, תוך בחינת ביצועים, מורכבות וידע על הערוץ.</p>

<p dir="rtl"><b>2. האם הוגדר גבול שמעבר לו למידה עדיפה על גילוי קלאסי?</b></p>

<p dir="rtl">לא. נקודות המעבר שנמצאו תלויות במודל הערוץ, ברמת ה-SNR, בשיטת השערוך ובמימושים שנבדקו.</p>

<p dir="rtl"><b>3. האם הוכח יתרון ייחודי ללמידה?</b></p>

<p dir="rtl">לא באופן כללי. חלק מהיתרון נובע מניצול ההקשר הזמני ומשיפור כלל ההחלטה. התרומה היא זיהוי התנאים שבהם המימושים הנלמדים שנבחנו מספקים יתרון.</p>

<p dir="rtl"><b>4. האם ניתן לטעון שהממסר פועל ללא ידע על הערוץ?</b></p>

<p dir="rtl">לא. הוא אינו מקבל את מקדמי הערוץ במפורש בזמן השימוש בניסויים הרלוונטיים, אך רוכש ידע על משפחת הערוצים במהלך האימון.</p>

<p dir="rtl"><b>5. אם MLSE מדויק יותר, מהי המשמעות המעשית של המחקר?</b></p>

<p dir="rtl">המחקר מראה שממסר נלמד קטן עשוי להיות חלופה לגלאים מבוססי מודל כאשר הידע הזמין על הערוץ מוגבל. עם זאת, לא הוכח יתרון כללי במורכבות, בזמן העיבוד או בביצועים.</p>

<p dir="rtl"><b>המסר המרכזי להגנה</b></p>

<p dir="rtl"><b>התרומה אינה המצאת עיקרון חדש, אלא אפיון אמפירי של היתרונות והמגבלות של ממסרים נלמדים במערכת תקשורת דו-הופית, כתלות בידע על הערוץ, בביצועים ובעלות החישובית.</b></p>

<p dir="rtl">כדאי לשמור על ניסוח זה גם בשקף המסקנות הסופי, כדי להבטיח עקביות עם הצגת התרומה ביחס ל-ViterbiNet בתחילת החלק המרכזי של עבודת המחקר.</p>

## 33. What the evidence does not cover

<p dir="rtl">מגבלות המחקר וכיווני מחקר עתידיים – עברית</p>
<p dir="rtl">לסיום, חשוב להגדיר את גבולות המסקנות הנתמכות בתוצאות עבודת המחקר.</p>

<p dir="rtl">מגבלות המחקר</p>

<p dir="rtl">מערכת התקשורת כוללת ממסר יחיד ללא קישור ישיר בין המקור ליעד, וערוצי ה-ISI שנבחנו כוללים עד שבעה מקדמים.</p>

<p dir="rtl">הממסרים בהשוואה הבסיסית אומנו על BPSK ולא קיבלו במפורש את משרעת הערוץ. בחלק מהניסויים נעשה שימוש בשלושה Seeds, ובחלק מההשוואות דווחה התוצאה הטובה ביותר מבין שלוש הרצות האימון. המבחנים הסטטיסטיים בוצעו ללא תיקון להשוואות מרובות.</p>

<p dir="rtl">לא נבחנו גלאים קלאסיים נוספים, כגון DFE ו-Reduced-State MLSE. בניסוי הקידוד, המפענח הקלאסי קיבל מידע על אמינות הסימבולים שלא היה זמין לרשתות הנלמדות.</p>

<p dir="rtl">נושאים שלא נבדקו</p>
<p dir="rtl">• אימון מקצה לקצה (End-to-End Training): הרשתות אומנו על ההופ הראשון בלבד, אך נמדדו ביעד.</p>
<p dir="rtl">• מקלט נלמד ביעד או תכנון משותף של הממסר והמקלט.</p>
<p dir="rtl">• התאמת ViterbiNet לממסר והשוואה מול Estimate-and-Forward.</p>
<p dir="rtl">• BER ביעד עבור ניסוי ה-BCJR, שנמדד במוצא הממסר בלבד.</p>
<p dir="rtl">• הפער בין ביצועי האימון לבדיקה, ולכן Overfitting לא הוכח.</p>
<p dir="rtl">• ביצועי ה-cGAN, שמומש אך לא הוערך.</p>
<p dir="rtl">• הסתגלות מקוונת והכללה למשפחות ערוצים שלא נכללו באימון.</p>
<p dir="rtl">• ביצועי חומרה, צריכת אנרגיה והשהיה מקצה לקצה.</p>
<p dir="rtl">כיווני מחקר עתידיים</p>

<p dir="rtl">אילו הייתי ממשיך את עבודת המחקר, הייתי מתחיל בהשוואה תחת מידע זהה על הערוץ עבור שתי הגישות ובפיתוח נקודת ייחוס אופטימלית למערכת הדו-הופית כולה. לאחר מכן, הייתי בוחן אימון הכולל את ההופ השני והתאמת ViterbiNet לפעולה בממסר.</p>
<p dir="ltr">Limitations and Future Work – English</p>
<p dir="ltr">Finally, it is important to define the boundaries of the experimental evidence.</p>

<p dir="ltr">Limitations</p>

<p dir="ltr">The system consists of a single relay without a direct source–destination link, and the evaluated ISI channels contain up to seven taps.</p>

<p dir="ltr">The canonical relays were trained on BPSK and were not explicitly given the channel magnitude. Several experiments use three seeds, and some comparisons report the best of three training runs. Statistical tests are not corrected for multiple comparisons.</p>

<p dir="ltr">Additional classical alternatives, including DFE and reduced-state MLSE, were not evaluated. In the coded study, the classical decoder received reliability information unavailable to the learned relays.</p>

<p dir="ltr">What was not evaluated</p>
<p dir="ltr">• End-to-end training through the second hop.</p>
<p dir="ltr">• A learned destination receiver or joint relay–receiver design.</p>
<p dir="ltr">• ViterbiNet at the relay and estimate-and-forward as a baseline.</p>
<p dir="ltr">• Destination BER for the relay-output BCJR control.</p>
<p dir="ltr">• The training–test gap; therefore, overfitting was not established.</p>
<p dir="ltr">• The implemented but unevaluated cGAN.</p>
<p dir="ltr">• Online adaptation and generalization beyond the training channel families.</p>
<p dir="ltr">• Hardware performance, energy consumption and end-to-end latency.</p>
<p dir="ltr">Future research</p>

<p dir="ltr">I would first provide both approaches with identical channel information and develop an optimal reference for the entire two-hop communication chain, where computationally tractable. The next steps would be end-to-end training through the second hop and adapting ViterbiNet to operate at the relay.</p>
<p dir="rtl">שאלות אפשריות של הבוחנים</p>
<p dir="rtl">1. מהי המגבלה המשמעותית ביותר במחקר?</p>

<p dir="rtl">היעדר השוואה תחת ידע זהה על הערוץ והיעדר נקודת ייחוס אופטימלית ל-BER ביעד במערכת הדו-הופית כולה.</p>

<p dir="rtl">2. מדוע לא ביצעת אימון מקצה לקצה?</p>

<p dir="rtl">המחקר התמקד בהשוואת פונקציות ממסר תחת מבנה מערכת מוגדר. אימון מקצה לקצה היה משנה את הגדרת בעיית הלמידה ומהווה הרחבה טבעית למחקר.</p>

<p dir="rtl">3. מדוע BCJR אינו נקודת ייחוס אופטימלית למערכת?</p>

<p dir="rtl">BCJR מאפשר גילוי אופטימלי במובן של מזעור הסתברות השגיאה השולית תחת מודל מתאים. אולם בניסוי הוא נבחן במוצא הממסר בלבד, ולא ביעד.</p>

<p dir="rtl">4. מה משמעות היעדר תיקון להשוואות מרובות?</p>

<p dir="rtl">המובהקות הסטטיסטית מתייחסת להשוואות נקודתיות, ולא מבטיחה מובהקות משותפת לכל ההשוואות.</p>

<p dir="rtl">5. מה היית משנה אילו התחלת את המחקר מחדש?</p>

<p dir="rtl">הייתי משווה תחת מידע זהה על הערוץ, מרחיב את קבוצת הגלאים הקלאסיים ובוחן פונקציית הפסד המתחשבת בביצועים ביעד.</p>
<p dir="rtl">המסר המרכזי להגנה: עבודת המחקר מזהה יתרונות ומגבלות בתרחישים מוגדרים, אך אינה מוכיחה עדיפות כללית של ממסרים נלמדים.</p>

<p dir="rtl">מומלץ להדגיש בסיום את שני כיווני המחקר הראשונים: שוויון במידע הזמין לשיטות ונקודת ייחוס אופטימלית למערכת כולה.</p>

## 34. close

<p dir="rtl"><b>סיכום וסיום – עברית</b></p>

<p dir="rtl">לסיכום, המסר המרכזי של עבודת המחקר הוא שכאשר מודל הערוץ ידוע, הגילוי הקלאסי משיג ביצועים טובים יותר, ובערוצים בעלי זיכרון קצר גם דורש פחות פעולות כפל. לעומת זאת, ממסר נלמד קטן עשוי לספק יתרון בתרחישים מסוימים שבהם המידע על הערוץ מוגבל.</p>

<p dir="rtl">זו התשובה לשאלת המחקר שהצגתי בתחילת ההרצאה, במסגרת התנאים והתרחישים שנבחנו.</p>

<p dir="rtl">עבודת המחקר, הקוד ונתוני הניסויים זמינים בקישורים המופיעים בשקף.</p>

<p dir="rtl"><b>תודה רבה על ההקשבה. אשמח לענות על שאלות.</b></p>

<p dir="ltr"><b>Final Conclusions – English</b></p>

<p dir="ltr">To conclude, the central message of this thesis is that when the channel model is known, classical detection achieves better performance and, for short-memory channels, requires fewer multiplications. A small learned relay, however, can offer an advantage in specific scenarios where channel information is limited.</p>

<p dir="ltr">This answers the research question I presented at the beginning, within the scope of the evaluated configurations.</p>

<p dir="ltr">The thesis, source code, and experimental data are available through the links on this slide.</p>

<p dir="ltr"><b>Thank you for your attention. I will be happy to answer any questions.</b></p>

<p dir="rtl"><b>דגש לדיוק מדעי:</b> החלפתי את הקביעה הגורפת שהגילוי הקלאסי זול יותר בהסתייגות המתייחסת לערוצים בעלי זיכרון קצר ולמספר פעולות הכפל. זאת משום שבשבעה מקדמי ערוץ, מספר פעולות הכפל של ה-MLP כבר נמוך יותר מזה של MLSE, אף שביצועי ה-MLSE עדיין טובים יותר.</p>

<p dir="rtl">מומלץ לומר את משפט הסיום באיטיות, תוך הדגשת ההבחנה בין <b>ידע על הערוץ, ביצועים ומורכבות חישובית</b> – שלושת המרכיבים המרכזיים של עבודת המחקר.</p>

<!-- section: Backup -->

## 35. Why the implemented AF is weak

<p dir="rtl">שקף גיבוי: חוזק קו הבסיס של AF – עברית</p>
<p dir="rtl">שקף זה עונה על שאלה מתודולוגית לגיטימית: האם היתרון של הממסר הנלמד נבע מבחירה בקו בסיס חלש מדי?</p>

<p dir="rtl">התשובה היא שבמידה מסוימת כן, ומגבלה זו מתועדת במפורש בעבודת המחקר.</p>

<p dir="rtl">במימוש ה-AF המקורי, הממסר מבצע Zero-Forcing ולאחר מכן נרמול הספק על פני בלוק שלם.</p>

<p dir="rtl">בערוץ Rayleigh, הספק הערוץ מתפלג אקספוננציאלית, ולכן:</p>
<p dir="ltr">\[</p>
<p dir="ltr">\mathbb{E}\left[\frac{1}{|h|^2}\right]=\infty</p>
<p dir="ltr">\]</p>

<p dir="rtl">כתוצאה מכך, מספר קטן של סימבולים שעברו דעיכה עמוקה (Deep Fades) משפיע באופן משמעותי על מקדם הנרמול של הבלוק כולו. לכן, ביצועי הממסר תלויים באורך הבלוק: ב-0 dB, ה-BER עולה מ-0.387 עבור 50 סימבולים ל-0.413 עבור 50,000 סימבולים.</p>

<p dir="rtl">כדי להתמודד עם מגבלה זו, הוספתי שני מימושי AF קונבנציונליים: הגבר משתנה (Variable Gain) והגבר קבוע (Fixed Gain).</p>

<p dir="rtl">ב-0 dB, הם משיגים BER של 0.342 ו-0.338, בהתאמה. בהשוואה אליהם, היתרון של ה-MLP מצטמצם ל-0.3 עד 0.7 נקודות אחוז בלבד.</p>

<p dir="rtl">היתרון של 0.3 נקודות אחוז נמצא מעט מחוץ לרווח הסמך של 95% של ה-MLP, אך רווח זה אינו כולל שונות בין הרצות אימון.</p>

<p dir="rtl">המסקנה היא שמימוש ה-AF המקורי הפריז בגודל היתרון של הממסרים הנלמדים, ולא בודד יתרון הנובע מעצם השימוש בלמידה.</p>

<p dir="ltr">Backup Slide: AF Baseline Strength – English</p>
<p dir="ltr">This backup slide addresses a legitimate methodological question: did the learned relay outperform an excessively weak baseline?</p>

<p dir="ltr">Partly, yes, and this limitation is explicitly documented in the thesis.</p>

<p dir="ltr">The original AF implementation applies zero-forcing followed by whole-block power normalization. Under Rayleigh fading, the inverse channel power has an infinite expectation. Consequently, deeply faded symbols disproportionately influence the normalization gain of the entire block.</p>

<p dir="ltr">At 0 dB, the BER increases from 0.387 for 50-symbol blocks to 0.413 for 50,000-symbol blocks.</p>

<p dir="ltr">To address this limitation, I included conventional variable-gain and fixed-gain AF baselines, achieving BERs of 0.342 and 0.338, respectively, at 0 dB.</p>

<p dir="ltr">Against these stronger baselines, the MLP&#x27;s advantage decreases to only 0.3–0.7 percentage points.</p>

<p dir="ltr">The smaller margin lies just outside the MLP&#x27;s 95% Monte Carlo confidence interval, which does not account for training variability.</p>

<p dir="ltr">The original AF implementation therefore overstated the learned relay&#x27;s advantage, and no learning-specific mechanism was isolated.</p>

## 36. The two-hop DF closed form

<p dir="rtl">שקף הגיבוי הזה גוזר את הנוסחה הסגורה של DF, שמשמשת לכיול הסימולטור. QPSK עם קוד Gray הוא בעצם שני ערוצי BPSK בלתי תלויים, ולכן אפשר לחשב לכל ביט בנפרד.</p>
<p dir="rtl">לביט אחד ב־Rayleigh fading, הסתברות השגיאה היא חצי, כפול 1 פחות שורש של גמא חלקי 1 ועוד גמא, כשגמא הוא ה־SNR לביט, כלומר חצי מ־Es/N0.</p>
<p dir="rtl">בשני הופים, ביט יוצא שגוי רק אם בדיוק הופ אחד הפך אותו, כי אם שני ההופים הופכים אותו, הוא חוזר להיות נכון. מזה מקבלים 2P כפול 1 פחות P.</p>
<p dir="rtl">זה 0.3333 ב־0 dB ו־0.0098 ב־20 dB, וה־DF שמדדתי מתאים לנוסחה בסטייה יחסית של עד 3.6 אחוז. זו בדיקת כיול לסימולטור, ולא הוכחה של כל תוצאה.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">This backup slide derives the DF closed form. Gray-coded QPSK is two independent BPSK channels.</p>
<p dir="ltr">For one bit under Rayleigh fading, the error probability is one half, times one minus the square root of gamma over one plus gamma, where gamma is the SNR per bit, half of Es/N0.</p>
<p dir="ltr">Over two hops, a bit is wrong only if exactly one hop flips it, which gives two P times one minus P.</p>
<p dir="ltr">That is 0.3333 at 0 dB and 0.0098 at 20 dB, and the measured DF matches within 3.6 percent.</p>

## 37. How uncertainty is reported

<p dir="rtl">השקף הזה מסביר איך דיווחתי על אי־הוודאות. כל נקודה בהשוואה הבסיסית היא 10 trials של 10,000 ביטים.</p>
<p dir="rtl">ההשוואות המזווגות הן מבחן Wilcoxon דו־צדדי על הפרשי מספרי השגיאות באותם trials, בלי תיקון להשוואות מרובות. והנקודה החשובה: אם לא דוחים, זה לא אומר ששתי השיטות שוות.</p>
<p dir="rtl">עם 10 זוגות, ה־p הקטן ביותר שאפשר לקבל הוא 2 חלקי 2 בחזקת 10, בערך 0.002. עם חמישה זוגות הוא 0.0625, ולכן חמישה זוגות לעולם לא יגיעו אל מתחת ל־0.05.</p>
<p dir="rtl">כשיש שלושה seeds אני משתמש ברווח סמך של t, עם מקדם 4.303, שהוא רחב בכוונה. וכשממסר לא מגיע ליעד, אני רושם lower bound, ולא מוחק את היעד. בעבר, כשיעדים כאלה נמחקו, ממסר Mamba חלש נראה טוב: ה־penalty שלו היה 4.69 dB, ואחרי התיקון הוא מעל 9.11.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Every point in the canonical comparison is 10 trials of 10,000 bits.</p>
<p dir="ltr">Paired comparisons use a two-sided Wilcoxon signed-rank test on the error counts, with no correction for multiple comparisons. Failing to reject does not mean that two methods are equal.</p>
<p dir="ltr">With ten pairs, the smallest attainable p-value is two over two to the tenth, about 0.002.</p>
<p dir="ltr">With three training seeds I use a t-interval, with a factor of 4.303. And when a relay misses a target, I report a lower bound rather than dropping the target. When such targets used to be dropped, a weak Mamba relay looked good: its penalty read 4.69 dB, and after the correction it is above 9.11.</p>

## 38. What reran exactly, and what moved

<p dir="rtl">האם אפשר לשחזר את טבלה 5.2? את העמודות הקלאסיות כן, ביט אחר ביט. את הנלמדות לא, כי המשקולות המקוריות ומצב מחולל המספרים האקראיים לא נשמרו.</p>
<p dir="rtl">לכן אימנתי מחדש עם אותם תקציבים, ואני מציג את זה כאימונים חדשים, ולא כשחזור.</p>
<p dir="rtl">חלק מהמספרים זזו. למשל, הפיזור בין ה־seeds של Mamba-2 בערוץ ה־QPSK עם ISI ירד מיותר מ־3.28 dB ל־0.97. הנקודה החשובה היא שאף מסקנה לא השתנתה, והסדר של הטוב מתוך שלושה נשמר בכל שלושת הערוצים. ועם אותו seed על אותה מכונה, שני אימוני MLP נתנו משקולות זהות ואת כל 110 ערכי ה־BER.</p>
<p dir="rtl">בנוסף, כל ערך בטבלאות נבדק מול הנתונים שנשמרו במאגר, ב־892 בדיקות, וכל ניסוי מקושר לסקריפט ול־commit שלו.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">Can Table 5.2 be reproduced? The classical columns can, bit for bit. The learned ones cannot, because the original weights and random-number-generator states were not saved.</p>
<p dir="ltr">So I retrained with the same budgets, and I present these as new training runs, not as a replay.</p>
<p dir="ltr">Some numbers moved. For example, the Mamba-2 seed spread on the QPSK ISI channel went from above 3.28 dB to 0.97. But no conclusion changed, and with the same seed on the same machine the results are identical.</p>

## 39. Likely machine-learning questions, short answers

<p dir="rtl">שקף הגיבוי הזה מרכז שאלות שחוקר בתחום למידת המכונה עשוי לשאול, עם תשובה קצרה לכל אחת. כדאי להתכונן במיוחד לשלוש מהן.</p>
<p dir="rtl">שאלה 1: למה האימון היה על BPSK ברעש לבן, והבדיקה על QPSK עם Rayleigh fading? זו החלטת תכנון: denoiser אחד לכל ציר, שלא תלוי בערוץ. כל ציר נושא פלוס או מינוס 1 חלקי שורש 2, כלומר הזזה של 3 dB, ולא נעשה ablation של SNR אימון יחיד.</p>
<p dir="rtl">שאלה 4: האם ה־hyperparameters כוונו לכל מודל? הם מדווחים כמו שהורצו, בטבלה 4.2, והטענות הן על המודלים שמומשו, ולא על הארכיטקטורות באופן כללי.</p>
<p dir="rtl">שאלה 9: למה לא לתת לרשת את ה־channel magnitude? זה פער ידוע: ה־zero forcing משתמש במקדם הערוץ, הרשת לא, וה־matched decoder קיבל את הספק הערוץ של ההופ הראשון. הצעד הבא הוא מידע שווה לשני הצדדים.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">This backup slide collects likely machine-learning questions, each with a short answer. Questions 1, 4 and 9 are the ones to prepare best.</p>

## 40. Sources the slides rely on

<p dir="rtl">אלה המקורות שהשקפים נשענים עליהם, מחולקים לפי נושא, במספור של רשימת המקורות בעבודה, שיש בה 52 מקורות. מקור 24, ViterbiNet, הוא העבודה הקרובה ביותר, כפי שהצגתי בתחילת ההרצאה.</p>

<p dir="ltr">ENGLISH:</p>
<p dir="ltr">These are the references the slides rely on, numbered as in the thesis bibliography, which has 52 entries.</p>
