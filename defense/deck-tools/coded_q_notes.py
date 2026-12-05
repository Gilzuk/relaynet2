# Speaker notes for b-coded-questions: the user's nine Hebrew answers (condensed), then English.
# Formulas inside Hebrew lines are wrapped in LRM marks so they read left to right.
L = '‎'
def f(s):
    return L + s + L
HE = [
"שאלות אפשריות של הבוחנים – מטריקה מותאמת בממסור מקודד",
f"1. מדוע Zero-Forcing משנה את שונות הרעש? {f('y = hx + n')}, ולאחר החלוקה {f('ỹ = y/h = x + n/h')}. אם הספק הרעש המקורי הוא {f('σn²')}, לאחר החלוקה הוא {f('σn²/|h|²')}: ככל שמשרעת הערוץ קטנה יותר, הרעש חזק יותר.",
f"2. מה ההבדל בין המטריקות? המקורית {f('|ỹ − x|²')}, והמותאמת {f('|h|²·|ỹ − x|²')}, השקולה ל־{f('|y − hx|²')}. היא נותנת משקל גבוה לתצפיות אמינות ונמוך לתצפיות רועשות.",
f"3. האם התיקון בוצע רק ביעד? לא. לפי סעיף 5.5.1 הוא בוצע גם במפענח הקלאסי בממסר וגם ביעד: בממסר {f('|h1|²')}, ביעד {f('|h2|²')}, ועבור AF השונות המצטברת של שני ההופים.",
"4. האם הרשתות אומנו מחדש? לא. שתי גרסאות הפלט של ה־MLP בעל 756 הפרמטרים משתמשות באותן משקולות; השתנו מטריקות הפענוח, לא האימון.",
f"5. מה ההבדל בין Hard MLP ל־Soft MLP? בפלט הקשיח נבחר הסימבול בעל ההסתברות הגבוהה ביותר, {f('s at argmax pk')}; בפלט הרך משודר הממוצע המשוקלל {f('Σ pk·sk')} על ארבע נקודות הקונסטלציה. אותה רשת מאומנת.",
f"6. מה גודל היתרון ב־20 dB? Matched Block-DF: שלוש שגיאות ביט, {f('BER = 10⁻⁶')}. Soft MLP, התוצאה הטובה מבין גרסאות ה־MLP: 2,667 שגיאות, {f('BER = 8.89×10⁻⁴')}. ה־BER של Block-DF נמוך פי 889.",
"7. האם ההשוואה הוגנת? יש אי־סימטריה במידע: המפענח הקלאסי מקבל את משרעת הערוץ, והרשת אינה מקבלת אותה במפורש. השוואה מול MLP שמקבל גם את אמינות התצפיות היא כיוון טבעי למחקר עתידי.",
"8. מדוע השקלול אינו משפר בהכרח את ה־MLP? השקלול ביעד מביא בחשבון רק את אמינות ההופ השני, לא את ההסתברות שהממסר שידר סימבול שגוי, ולכן ייתכן שתינתן אמינות גבוהה לסימבול שגוי שעבר בהופ שני איכותי. זו פרשנות אפשרית מהעבודה; המנגנון לא בודד בניסוי.",
"9. האם גם Mamba נחות מ־Block-DF? לא ניתן להסיק זאת: ממסר ה־Mamba המקודד לא נבדק מחדש עם המטריקות המותאמות.",
"לדיוק: התיקון בממסר וביעד; 2,667 השגיאות הן של Soft MLP עם מטריקת יעד לא־משוקללת; 30 ניסויים מזווגים בכל אחת משש רמות SNR; המטריקה המשוקללת ביעד מותאמת להופ השני בלבד. מקור: סעיף 5.5.1, עמ' 55–57, טבלה 5.4.",
]
EN = [
"1. Why does ZF change the noise variance? y = hx + n; after ZF, ỹ = y/h = x + n/h, so noise power σn² becomes σn²/|h|²: the weaker the channel, the stronger the noise.",
"2. Which metric changed? Unweighted |ỹ − x|²; matched |h|²·|ỹ − x|², equal to |y − hx|². Reliable observations weigh more, noisy ones less.",
"3. Only at the destination? No (§5.5.1): the relay decoder uses |h1|², the destination |h2|², AF the end-to-end variance of both hops.",
"4. Retrained? No. Both read-outs of the 756-parameter MLP keep the same weights; only the decoding metrics changed.",
"5. Hard vs soft? Hard sends the most probable symbol, s at argmax pk; soft sends Σ pk·sk over the four points. Same network.",
"6. Gap at 20 dB? Matched block DF: 3 bit errors, BER 10⁻⁶. Soft MLP, the better MLP: 2,667 errors, BER 8.89×10⁻⁴. 889 times lower.",
"7. Fair? Information asymmetry: the classical decoder gets the channel magnitude, the network does not. An MLP also given reliability is future work.",
"8. Why doesn't weighting help the MLP? It models hop 2 only, not a wrong relay symbol, which a strong hop 2 may then trust. An interpretation; the mechanism was not isolated.",
"9. Is coded Mamba inferior too? Not shown: it was not rerun with matched metrics.",
]
LRM, RLM = '‎', '‏'
lines = [RLM + l + RLM for l in HE] + ['', 'ENGLISH:'] + [LRM + l + LRM for l in EN]
text = '\n'.join(lines)
if __name__ == '__main__':
    print('characters:', len(text), '| <br> form:', len(text.replace('\n', '<br>')), '| Hebrew', sum(len(l) for l in HE), '| English', sum(len(l) for l in EN))
