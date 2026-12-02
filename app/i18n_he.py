"""Hebrew translations of the app's UI text, keyed by the English source string.

Terminology (kept consistent everywhere):
  visit ביקור · visitor גולש · returning / new visitor גולש חוזר / גולש חדש · purchase rate שיעור רכישה
  purchase probability הסתברות רכישה · threshold סף · rule הכלל · segment פלח · likely buyer קונה צפוי
  hesitant מתלבט · unlikely to buy לא צפוי לקנות · coupon קופון · live chat צ'אט חי · no action ללא פעולה
  agent סוכן · gate שער אימות · fallback template תבנית גיבוי · pipeline תהליך העיבוד · test set סט המבחן
  validation set סט האימות · model card כרטיס מודל · cohort קבוצה · simulation סימולציה
Ranges are written in words ("בין 20% ל-50%") so numbers never reorder in right-to-left text.
Placeholders in braces must stay exactly as in the English key.
"""

HE: dict[str, str] = {
    # ---------------------------------------------------------------- navigation and sidebar
    "Dashboard": "לוח בקרה",
    "Analysis": "ניתוח",
    "Pipeline": "תהליך העיבוד",
    "Home": "דף הבית",
    "Overview": "סקירה כללית",
    "Visit simulation": "סימולציית ביקור",
    "Store floor": "רצפת החנות",
    "Session explorer": "סייר הביקורים",
    "Customer insights": "תובנות לקוחות",
    "Cohort compare": "השוואת קבוצות",
    "Model performance": "ביצועי המודל",
    "Agents & pipeline": "סוכנים ותהליך",
    "Data & contract": "נתונים וחוזה",
    "Settings": "הגדרות",
    "Language": "שפה",
    "Dark mode": "מצב כהה",
    "Simulation mode": "מצב סימולציה",
    "Completed visits from the UCI Online Shoppers dataset are replayed. Nothing here is live traffic.":
        "האפליקציה מריצה מחדש ביקורים שהסתיימו, מתוך מאגר הנתונים <bdi>UCI Online Shoppers</bdi>. "
        "שום דבר כאן אינו תנועה בזמן אמת.",
    "Main model": "המודל הראשי",
    "gradient boosting, no PageValues": "Gradient Boosting, ללא PageValues",
    "Test ROC-AUC <b>{roc}</b> · PR-AUC <b>{pr}</b>": "ROC-AUC במבחן <b>{roc}</b> · PR-AUC <b>{pr}</b>",
    "Fixed rule": "כלל קבוע",
    "buyer from {hi} · hesitant {lo} to {hi} · unlikely below {lo}":
        "קונה צפוי מ-{hi} · מתלבט בין {lo} ל-{hi} · לא צפוי מתחת ל-{lo}",

    # ---------------------------------------------------------------- shared components (ui.py)
    "January": "ינואר", "February": "פברואר", "March": "מרץ", "April": "אפריל", "May": "מאי",
    "June": "יוני", "July": "יולי", "August": "אוגוסט", "September": "ספטמבר", "October": "אוקטובר",
    "November": "נובמבר", "December": "דצמבר",
    "Jan": "ינו׳", "Feb": "פבר׳", "Mar": "מרץ", "Apr": "אפר׳", "Jun": "יוני", "Jul": "יולי",
    "Aug": "אוג׳", "Sep": "ספט׳", "Oct": "אוק׳", "Nov": "נוב׳", "Dec": "דצמ׳",
    "Returning": "חוזר", "New": "חדש", "Other": "אחר",
    "Likely buyer": "קונה צפוי",
    "Hesitant": "מתלבט",
    "Unlikely to buy": "לא צפוי לקנות",
    "This visit already looks like a purchase. Interrupting it adds nothing.":
        "הביקור הזה כבר נראה כמו רכישה. התערבות לא תוסיף כאן דבר.",
    "A real chance to buy, but undecided. This is the window where a nudge pays off.":
        "יש סיכוי ממשי לרכישה, אבל הגולש עדיין לא החליט. זה בדיוק החלון שבו דחיפה קטנה משתלמת.",
    "Most likely just browsing. An offer here would mostly be wasted spend.":
        "כנראה רק מסתכל. הצעה כאן תהיה ברוב המקרים הוצאה מבוזבזת.",
    "Offer a discount coupon": "הצעת קופון הנחה",
    "Returning visitors already trust the store. A small incentive is often enough to close.":
        "גולשים חוזרים כבר סומכים על החנות. תמריץ קטן מספיק לעיתים קרובות כדי לסגור את הרכישה.",
    "Invite to a live chat": "הזמנה לצ'אט חי",
    "New visitors don't know the store yet. Help and reassurance come before discounts.":
        "גולשים חדשים עוד לא מכירים את החנות. עזרה וביטחון קודמים להנחות.",
    "No intervention": "ללא התערבות",
    "Leave the visit alone. Spend the budget where it can change the outcome.":
        "לא להפריע לביקור. את התקציב כדאי להשקיע במקום שבו הוא יכול לשנות את התוצאה.",
    "Coupon": "קופון",
    "Live chat": "צ'אט חי",
    "No action": "ללא פעולה",
    "Model artifacts not found. Run `python -m src.flow` first.":
        "קובצי המודל לא נמצאו. יש להריץ קודם את `python -m src.flow`.",
    "not generated": "לא נוצר",
    "✓ Agent · {model} · passed the gate": "✓ סוכן · {model} · עבר את שער האימות",
    "Fallback template · passed the gate": "תבנית גיבוי · עברה את שער האימות",
    "Simulation · completed visits": "סימולציה · ביקורים שהסתיימו",
    "Pipeline {date}": "תהליך העיבוד {date}",
    "visits": "ביקורים",
    "Flow of {unit} through the decision": "זרימת ה{unit} דרך ההחלטה",

    # ---------------------------------------------------------------- store floor
    "Dashboard · simulation at scale": "לוח בקרה · סימולציה בהיקף מלא",
    "Open the store and watch the {n} held-out test visits walk in, month by month. Each one is scored by the "
    "model and the fixed rule decides on the spot: a coupon, a chat, or nothing. These are completed visits "
    "replayed, not live traffic, and no AI agent is called here.":
        "פותחים את החנות וצופים ב-{n} ביקורי סט המבחן נכנסים, חודש אחרי חודש. המודל מחשב לכל ביקור הסתברות, "
        "והכלל הקבוע מחליט במקום: קופון, צ'אט או כלום. אלה ביקורים שהסתיימו ומורצים מחדש, לא תנועה בזמן אמת, "
        "ואף סוכן AI לא מופעל בעמוד הזה.",
    "Pause": "השהיה",
    "Open the store": "פתיחת החנות",
    "Reopen the store": "פתיחה מחדש",
    "Resume": "המשך",
    "Traffic": "עומס",
    "Calm": "רגוע",
    "Busy": "עמוס",
    "Black Friday": "בלאק פריידיי",
    "Next visitor": "הגולש הבא",
    "Skip to closing time": "דילוג לסגירה",
    "Reset": "איפוס",
    "The store is empty. Press <b>Open the store</b> to let the visitors in.":
        "החנות ריקה. לוחצים על <b>פתיחת החנות</b> כדי להכניס את הגולשים.",
    "weekend": "סוף שבוע",
    "Visit #{n}": "ביקור #{n}",
    "Let them buy": "לתת לקנות",
    "Just browsing": "רק מסתכל",
    "Floor map: {pos} of {n} visitors": "מפת החנות: {pos} מתוך {n} גולשים",
    "Coupon (hesitant, returning)": "קופון (מתלבט, חוזר)",
    "Chat (hesitant, new)": "צ'אט (מתלבט, חדש)",
    "Likely buyer · left alone": "קונה צפוי · ללא התערבות",
    "Hesitant, visitor type “Other” · left alone": "מתלבט, סוג גולש „אחר” · ללא התערבות",
    "Unlikely · left alone": "לא צפוי · ללא התערבות",
    "Not arrived yet": "עוד לא נכנס",
    "Visitors so far": "גולשים עד עכשיו",
    "of {n} · now in {month}": "מתוך {n} · כרגע ב{month}",
    "Coupons offered": "קופונים שהוצעו",
    "hesitant returning visitors": "גולשים חוזרים מתלבטים",
    "Chats opened": "צ'אטים שנפתחו",
    "hesitant new visitors": "גולשים חדשים מתלבטים",
    "Left alone": "ללא התערבות",
    "the rule said no action": "הכלל קבע שאין צורך בפעולה",
    "Acted on": "קיבלו פעולה",
    "of the visitors so far": "מהגולשים עד עכשיו",
    "Arrivals": "כניסות",
    "newest first · bar = purchase probability, ticks at the two fixed thresholds":
        "החדש ביותר למעלה · הפס = הסתברות רכישה, הסימונים = שני הספים הקבועים",
    "Floor map": "מפת החנות",
    "one square per visit, in arrival order": "ריבוע לכל ביקור, לפי סדר הכניסה",
    "Paused on visit #{n}. Open it to see why the model scored it this way and what the agent would write.":
        "מושהה על ביקור #{n}. אפשר לפתוח אותו ולראות למה המודל נתן לו את הציון הזה ומה הסוכן היה כותב.",
    "Open in simulation →": "פתיחה בסימולציה ←",
    "Closing time. All {n} visitors came through: {c} coupons, {h} chats, and {a} visits left alone.":
        "החנות נסגרה. כל {n} הגולשים עברו בה: {c} קופונים, {h} צ'אטים ו-{a} ביקורים ללא התערבות.",
    "How these visits really ended": "איך הביקורים האלה הסתיימו בפועל",
    "the recorded outcome of the visitors so far": "התוצאה שתועדה עבור הגולשים עד עכשיו",
    "Likely buyers": "קונים צפויים",
    "Got a coupon": "קיבלו קופון",
    "Got a chat": "קיבלו צ'אט",
    "Unlikely": "לא צפויים לקנות",
    "bought · {n} visits": "קנו · {n} ביקורים",
    "The dataset was recorded without any coupons or chats, so these rates are what happened <b>with no "
    "intervention</b>. They show which visitors the rule picks, not how well a coupon or a chat works.":
        "הנתונים נאספו בלי קופונים ובלי צ'אטים, ולכן השיעורים האלה מתארים מה קרה <b>ללא התערבות</b>. "
        "הם מראים אילו גולשים הכלל בוחר, ולא עד כמה קופון או צ'אט עובדים.",

    # ---------------------------------------------------------------- settings
    "Locked by policy": "נעול לפי מדיניות",
    "Set in config": "מוגדר בקובץ התצורה",
    "Live value": "ערך חי",
    "Pipeline · configuration": "תהליך העיבוד · תצורה",
    "Every rule the app runs on, read directly from the configuration file. Nothing on this page can be edited "
    "here: the decision policy was fixed in advance, and changes go through a reviewed pull request.":
        "כל הכללים שהאפליקציה פועלת לפיהם, כפי שהם נקראים ישירות מקובץ התצורה. אי אפשר לערוך כאן שום דבר: "
        "מדיניות ההחלטה נקבעה מראש, וכל שינוי עובר דרך Pull Request שנבדק.",
    "Read-only by design": "לקריאה בלבד, במכוון",
    "The thresholds, intervention rules and coupon terms are policy, not preferences. They live in "
    "<code>src/config.yaml</code>, and the thresholds were validated on the validation split only. Configuration "
    "fingerprint <code>{fp}</code>.":
        "הספים, כללי ההתערבות ותנאי הקופון הם מדיניות, לא העדפה אישית. הם שמורים בקובץ "
        "<code>src/config.yaml</code>, והספים אומתו על סט האימות בלבד. טביעת האצבע של התצורה: <code>{fp}</code>",
    "🔒 Locked by policy: may change only with the supervisor's approval. ⚙ Set in config: an operational setting, "
    "changed through a pull request. ● Live value: measured right now.":
        "🔒 נעול לפי מדיניות: אפשר לשנות רק באישור המנחה. ⚙ מוגדר בקובץ התצורה: הגדרה תפעולית שמשתנה דרך "
        "Pull Request. ● ערך חי: נמדד ברגע זה.",
    "Decision policy": "מדיניות ההחלטה",
    "Model": "מודל",
    "Intervention agent": "סוכן ההתערבות",
    "Usage & cost": "שימוש ועלות",
    "Change control": "בקרת שינויים",
    "Purchase probability segments": "פלחי הסתברות הרכישה",
    "how a probability becomes a segment": "איך הסתברות הופכת לפלח",
    "Likely buyer from": "הסף לקונה צפוי",
    "A visit at or above this probability is treated as a likely buyer.":
        "ביקור שההסתברות שלו שווה לערך הזה או גבוהה ממנו נחשב לקונה צפוי.",
    "Unlikely below": "הסף ללא צפוי לקנות",
    "A visit below this probability is treated as unlikely to buy.":
        "ביקור שההסתברות שלו נמוכה מהערך הזה נחשב ללא צפוי לקנות.",
    "Everything in between: the only segment where an intervention can pay off.":
        "כל מה שביניהם: הפלח היחיד שבו התערבות יכולה להשתלם.",
    "Intervention rules": "כללי ההתערבות",
    "what the rule does for each segment and visitor type": "מה הכלל עושה בכל פלח ולכל סוג גולש",
    "{v} visitor": "גולש {v}",
    "Segment": "פלח",
    "Each cell is computed by the same function the pipeline uses, so this table cannot drift from the real "
    "behavior. 🔒 Locked by policy.":
        "כל תא מחושב באותה פונקציה שתהליך העיבוד משתמש בה, כך שהטבלה לא יכולה לסטות מההתנהגות האמיתית. "
        "🔒 נעול לפי מדיניות.",
    "How the thresholds were validated": "איך הספים אומתו",
    "validation split only · the test split was not used": "על סט האימות בלבד · סט המבחן לא שימש לכך",
    "Every segment contains sessions": "בכל פלח יש ביקורים",
    "Purchase rate is ordered: buyer > hesitant > unlikely":
        "שיעור הרכישה מסודר כצפוי: קונה צפוי, אחריו מתלבט, ואחריו לא צפוי לקנות",
    "Buyer segment converts above the overall rate": "שיעור הרכישה בפלח הקונים הצפויים גבוה מהשיעור הכללי",
    "Unlikely segment converts below the overall rate": "שיעור הרכישה בפלח הלא צפויים לקנות נמוך מהשיעור הכללי",
    "Visits": "ביקורים",
    "Share": "חלק",
    "Predicted": "חזוי",
    "Actually bought": "קנו בפועל",
    "the model every page of the app uses": "המודל שכל עמודי האפליקציה משתמשים בו",
    "The model that scores every visit in the app.": "המודל שמחשב ציון לכל ביקור באפליקציה.",
    "Algorithm": "אלגוריתם",
    "Chosen on validation PR-AUC.": "נבחר לפי PR-AUC על סט האימות.",
    "Excluded features": "משתנים שהוצאו",
    "PageValues is recorded too close to checkout, so it gives the answer away. The main model never sees it.":
        "PageValues נרשם קרוב מדי לתשלום, ולכן הוא מסגיר את התשובה. המודל הראשי אף פעם לא רואה אותו.",
    "none": "אין",
    "Features used": "משתנים בשימוש",
    "Behavior, time on site, month, visitor type and technical fields.":
        "התנהגות, זמן באתר, חודש, סוג גולש ושדות טכניים.",
    "{n} features": "{n} משתנים",
    "Comparison model": "מודל ההשוואה",
    "With PageValues. Shown only in the evaluation, never used for a decision.":
        "כולל PageValues. מוצג רק בהערכה ולעולם לא משמש להחלטה.",
    "Data and reproducibility": "נתונים ושחזוריות",
    "how the data were split": "איך הנתונים חולקו",
    "Target": "משתנה המטרה",
    "What the model predicts: did the visit end in a purchase.": "מה המודל חוזה: האם הביקור הסתיים ברכישה.",
    "Random seed": "זרע אקראיות",
    "The same seed gives the same split and the same model.": "אותו זרע נותן את אותה חלוקה ואת אותו מודל.",
    "Split": "חלוקה",
    "Train / validation / test, stratified so each keeps the same purchase rate.":
        "אימון / אימות / מבחן, בחלוקה מרובדת כך שבכל חלק נשמר אותו שיעור רכישה.",
    "Raw data": "נתונים גולמיים",
    "The UCI Online Shoppers Purchasing Intention dataset.": "מאגר הנתונים UCI Online Shoppers Purchasing Intention.",
    "What the agent may do": "מה הסוכן רשאי לעשות",
    "it writes the wording after the rule has decided, nothing more": "הוא כותב את הנוסח אחרי שהכלל החליט, ותו לא",
    "Agent enabled": "הסוכן פעיל",
    "When off, every visit gets the fallback template.": "כשהוא כבוי, כל ביקור מקבל את תבנית הגיבוי.",
    "on": "פעיל",
    "off": "כבוי",
    "Runs after": "פועל אחרי",
    "The model scores, the rule decides, and only then does the agent write.":
        "המודל מחשב ציון, הכלל מחליט, ורק אז הסוכן כותב.",
    "coupon / chat decisions only": "החלטות קופון או צ'אט בלבד",
    "Coupon discount": "הנחת הקופון",
    "Fixed here. The agent may not change it, and the gate checks it.":
        "נקבעת כאן. הסוכן לא רשאי לשנות אותה, ושער האימות בודק זאת.",
    "Coupon code prefix": "תחילית קוד הקופון",
    "Every code starts with this prefix.": "כל קוד מתחיל בתחילית הזאת.",
    "Coupon valid for": "תוקף הקופון",
    "How long a coupon stays valid.": "כמה זמן הקופון בתוקף.",
    "{n} hours": "{n} שעות",
    "Language model": "מודל השפה",
    "used only to write the message": "משמש רק לכתיבת ההודעה",
    "Provider · model": "ספק · מודל",
    "Small and inexpensive; structured output works reliably.": "קטן וזול; פלט מובנה עובד בו באופן אמין.",
    "Temperature": "טמפרטורה",
    "How varied the wording is. The decision itself is never random.":
        "עד כמה הניסוח מגוון. ההחלטה עצמה אף פעם אינה אקראית.",
    "Timeout": "זמן קצוב",
    "After this, the fallback template is used.": "אחרי הזמן הזה משתמשים בתבנית הגיבוי.",
    "{n} s": "{n} שניות",
    "Validation gate limits": "מגבלות שער האימות",
    "a message longer than these fails the gate": "הודעה ארוכה מזה נכשלת בשער האימות",
    "Headline": "כותרת",
    "Maximum characters.": "מספר תווים מרבי.",
    "Message": "הודעה",
    "Button text": "טקסט הכפתור",
    "Fallback templates": "תבניות גיבוי",
    "what a visitor sees when the agent fails or a usage cap is reached":
        "מה הגולש רואה כשהסוכן נכשל או כשמגיעים למכסת השימוש",
    "The coupon code is shown here with a placeholder suffix. The store writes to its visitors in English, so the "
    "templates stay in English.":
        "קוד הקופון מוצג כאן עם סיומת לדוגמה. החנות פונה לגולשים שלה באנגלית, ולכן התבניות נשארות באנגלית.",
    "AI usage caps": "מכסות שימוש ב-AI",
    "protect the API credit on the public app · cost only, the decision is unaffected":
        "שומרות על קרדיט ה-API באפליקציה הציבורית · נוגעות לעלות בלבד, ההחלטה לא מושפעת",
    "Per browser session": "לכל חלון דפדפן",
    "AI-written messages one visitor can request.": "הודעות שנכתבות ב-AI שגולש אחד יכול לבקש.",
    "{n} messages": "{n} הודעות",
    "Per day, whole app": "ליום, לכל האפליקציה",
    "Shared by all visitors. Resets at midnight UTC.": "משותפת לכל הגולשים. מתאפסת בחצות לפי UTC.",
    "Left in this session": "נשארו בחלון הזה",
    "After the cap, visitors see the fallback template.": "אחרי שמגיעים למכסה, הגולשים רואים את תבנית הגיבוי.",
    "Pages that never call the AI": "עמודים שאף פעם לא פונים ל-AI",
    "free to use as much as you like": "אפשר להשתמש בהם כמה שרוצים, בלי עלות",
    "Overview, Store floor, Session explorer, Customer insights, Cohort compare, Model performance, Agents & "
    "pipeline, Data & contract and Settings only read files the pipeline wrote. Only the “Write the message” "
    "button in the Visit simulation calls the language model.":
        "סקירה כללית, רצפת החנות, סייר הביקורים, תובנות לקוחות, השוואת קבוצות, ביצועי המודל, סוכנים ותהליך, "
        "נתונים וחוזה והגדרות רק קוראים קבצים שתהליך העיבוד כתב. רק הכפתור „כתיבת ההודעה” בסימולציית הביקור "
        "פונה למודל השפה.",
    "Who may change what": "מי רשאי לשנות מה",
    "every change is a pull request; some also need approval": "כל שינוי עובר כ-Pull Request; חלק מהשינויים גם דורשים אישור",
    "Needs the supervisor's approval": "דורש את אישור המנחה",
    "The flow of the pipeline, the thresholds, the intervention rules, and what the agent is allowed to do "
    "(including the coupon terms).":
        "הזרימה של תהליך העיבוד, הספים, כללי ההתערבות ומה שהסוכן רשאי לעשות (כולל תנאי הקופון).",
    "Pull request": "בקשת שינוי (Pull Request)",
    "Operational settings: the language model, temperature, timeout, message limits, fallback wording and usage caps.":
        "הגדרות תפעוליות: מודל השפה, הטמפרטורה, הזמן הקצוב, מגבלות ההודעה, נוסח הגיבוי ומכסות השימוש.",
    "No change to the rules": "בלי שינוי בכללים",
    "New pages and views that only read what the pipeline wrote, like this one.":
        "עמודים ותצוגות חדשים שרק קוראים את מה שתהליך העיבוד כתב, כמו העמוד הזה.",
    "This configuration": "התצורה הזאת",
    "use the fingerprint to confirm two copies are identical": "טביעת האצבע מאפשרת לוודא ששני עותקים זהים",
    "File": "קובץ",
    "The single source of every setting on this page.": "המקור היחיד לכל ההגדרות בעמוד הזה.",
    "Fingerprint": "טביעת אצבע",
    "First 12 characters of the file's SHA-256 hash.": "12 התווים הראשונים של גיבוב SHA-256 של הקובץ.",
    "Size": "גודל",
    "Bytes on disk.": "בייטים בדיסק.",
    "{n} bytes": "{n} בייטים",

    # ---------------------------------------------------------------- landing
    "Bought": "קנו",
    "Left": "עזבו",
    "Action": "פעולה",
    "Outcome": "תוצאה",
    "Written by the intervention agent · passed the gate": "נכתב על ידי סוכן ההתערבות · עבר את שער האימות",
    "agent": "סוכן",
    "Command center": "מרכז הבקרה",
    "Every test visit through the model and the rule: KPIs, the decision flow, gains and a campaign calculator.":
        "כל ביקורי המבחן עוברים דרך המודל והכלל: מדדים מרכזיים, זרימת ההחלטה, עקומת רווח ומחשבון קמפיין.",
    "Open the command center →": "למרכז הבקרה ←",
    "Replay one visit: its probability, what drove it, the rule's decision, the agent's message, and a what-if lab.":
        "הרצה חוזרת של ביקור אחד: ההסתברות שלו, מה השפיע עליה, ההחלטה של הכלל, ההודעה של הסוכן ומעבדת „מה אם”.",
    "Open the visit simulation →": "לסימולציית הביקור ←",
    "Filter, sort and export every scored visit. One click opens any of them in the simulation.":
        "סינון, מיון וייצוא של כל ביקור שקיבל ציון. לחיצה אחת פותחת כל אחד מהם בסימולציה.",
    "Open the session explorer →": "לסייר הביקורים ←",
    "When and who buys: months, visitor types, holidays, traffic sources, and what buyers do differently.":
        "מתי ומי קונה: חודשים, סוגי גולשים, חגים, מקורות תנועה, ומה קונים עושים אחרת.",
    "Open customer insights →": "לתובנות הלקוחות ←",
    "PR and ROC curves, lift by decile, calibration, feature importance and the model card.":
        "עקומות PR ו-ROC, שיפור לפי עשירונים, כיול, חשיבות משתנים וכרטיס המודל.",
    "Open model performance →": "לביצועי המודל ←",
    "The CrewAI Flow as a diagram: seven agents, every gate, and exactly what each agent wrote.":
        "ה-Flow של CrewAI כתרשים: שבעה סוכנים, כל שערי האימות, ובדיוק מה כל סוכן כתב.",
    "Open agents & pipeline →": "לסוכנים ולתהליך ←",
    "Light mode": "מצב בהיר",
    "How it works": "איך זה עובד",
    "Product": "המוצר",
    "Why trust it": "למה לסמוך עליו",
    "Agents": "סוכנים",
    "Open the dashboard →": "ללוח הבקרה ←",
    "NEW": "חדש",
    "Seven AI agents · one validated decision rule": "שבעה סוכני AI · כלל החלטה אחד שאומת",
    "Know who's about to buy.": "לדעת מי עומד לקנות.",
    "Step in only when it matters.": "ולהתערב רק כשזה משנה.",
    "ShopIntent AI scores every store visit, finds the hesitant shoppers worth a nudge, and lets an AI agent write "
    "the coupon or chat invite, after a fixed rule has decided.":
        "ShopIntent AI נותן ציון לכל ביקור בחנות, מאתר את הגולשים המתלבטים ששווה לדחוף, ונותן לסוכן AI לכתוב "
        "את הקופון או את ההזמנה לצ'אט, אחרי שכלל קבוע כבר קיבל את ההחלטה.",
    "Replay a visit": "הרצה חוזרת של ביקור",
    "{n} real shopping sessions": "{n} ביקורי קנייה אמיתיים",
    "No outcome leakage": "בלי זליגה של התוצאה",
    "Every agent output gated": "כל פלט של סוכן עובר שער אימות",
    "Test visits": "ביקורי מבחן",
    "Purchase rate": "שיעור רכישה",
    "Visits to act on": "ביקורים לטיפול",
    "Buyers in view": "קונים בטווח הראייה",
    "Decision flow": "זרימת ההחלטה",
    "completed sessions from one online store, one year (UCI, CC BY 4.0)":
        "ביקורים שהסתיימו, מחנות מקוונת אחת, לאורך שנה (UCI, CC BY 4.0)",
    "better than random at finding buyers (PR-AUC {m} vs {b})":
        "טוב יותר מניחוש אקראי באיתור קונים (PR-AUC של {m} לעומת {b})",
    "of buyers are in the {p} of visits the model flags": "מהקונים נמצאים בתוך {p} מהביקורים שהמודל מסמן",
    "validation gates passed in the last pipeline run": "שערי אימות עברו בהרצה האחרונה של תהליך העיבוד",
    "From a click trail to the right nudge, in four steps": "ממסלול הקליקים לדחיפה הנכונה, בארבעה צעדים",
    "The model and the rule make the decision. The agent only writes the words, and a gate checks them before anyone "
    "sees them.":
        "המודל והכלל מקבלים את ההחלטה. הסוכן רק כותב את המילים, ושער אימות בודק אותן לפני שמישהו רואה אותן.",
    "Score the visit": "ציון לביקור",
    "Gradient boosting reads pages, time, exit rates, month and visitor type. <code>PageValues</code> is left out.":
        "מודל Gradient Boosting קורא עמודים, זמן, שיעורי יציאה, חודש וסוג גולש. <code>PageValues</code> לא נכלל.",
    "Place it in a segment": "שיבוץ בפלח",
    "Fixed before training: buyer from {hi}, hesitant from {lo} to {hi}, unlikely below {lo}.":
        "נקבע לפני האימון: קונה צפוי החל מ-{hi}, מתלבט בין {lo} ל-{hi}, לא צפוי לקנות מתחת ל-{lo}.",
    "Apply the rule": "הפעלת הכלל",
    "Hesitant and returning gets a coupon, hesitant and new gets a chat. Everyone else is left alone.":
        "גולש מתלבט וחוזר מקבל קופון, גולש מתלבט וחדש מקבל צ'אט. כל השאר לא מוטרדים.",
    "Let the agent write": "הסוכן כותב",
    "The agent writes the message. The discount and code come from config, and a gate checks every word.":
        "הסוכן כותב את ההודעה. ההנחה והקוד מגיעים מקובץ התצורה, ושער אימות בודק כל מילה.",
    "The product": "המוצר",
    "One app for the store, the analyst and the data scientist": "אפליקציה אחת לחנות, לאנליסט ולמדען הנתונים",
    "Connected pages, all reading the same validated artifacts the pipeline produces.":
        "עמודים מחוברים, שכולם קוראים את אותם תוצרים מאומתים שתהליך העיבוד מייצר.",
    "Built to be honest about what it knows": "בנוי לומר ביושר מה הוא יודע",
    "The easy shortcuts would have made the numbers look better. Each one was turned down on purpose.":
        "קיצורי דרך קלים היו משפרים את המספרים. על כל אחד מהם ויתרנו במכוון.",
    "Guardrails, not promises": "מנגנוני הגנה, לא הבטחות",
    "A simulation, not live traffic": "סימולציה, לא תנועה בזמן אמת",
    "The data are completed sessions, so the app replays visits instead of claiming real time.":
        "הנתונים הם ביקורים שהסתיימו, ולכן האפליקציה מריצה אותם מחדש ולא מתיימרת לפעול בזמן אמת.",
    "Thresholds fixed in advance": "ספים שנקבעו מראש",
    "Set before training, checked on validation only, never tuned on the test set.":
        "נקבעו לפני האימון, נבדקו על סט האימות בלבד, ואף פעם לא כוונו לפי סט המבחן.",
    "Agents never decide": "סוכנים לא מחליטים",
    "The model gives the probability and the rule decides. Agents explain and write, and each one has a gate and a "
    "fallback.":
        "המודל נותן את ההסתברות והכלל מחליט. הסוכנים מסבירים וכותבים, ולכל אחד מהם יש שער אימות ותבנית גיבוי.",
    "Every number traced": "כל מספר ניתן למעקב",
    "Gates reject any agent text with a number that isn't in the computed facts.":
        "שערי האימות פוסלים כל טקסט של סוכן שמופיע בו מספר שאינו מופיע בעובדות שחושבו.",
    "The model we chose not to ship": "המודל שבחרנו לא להפעיל",
    "<code>PageValues</code> is computed from pages that led to a purchase, so it already contains the answer. With "
    "it, the scores look excellent, but it could never be known during a visit.":
        "<code>PageValues</code> מחושב מעמודים שהובילו לרכישה, ולכן הוא כבר מכיל את התשובה. איתו הציונים נראים "
        "מצוינים, אבל אי אפשר לדעת את ערכו בזמן הביקור.",
    "With PageValues (leaks the answer)": "עם PageValues (מסגיר את התשובה)",
    "Main model, shipped": "המודל הראשי, שבשימוש",
    "Random guessing": "ניחוש אקראי",
    "The comparison model exists only to measure what the leak is worth. It never makes a decision.":
        "מודל ההשוואה קיים רק כדי למדוד כמה הזליגה שווה. הוא אף פעם לא מקבל החלטה.",
    "Under the hood": "מתחת למכסה המנוע",
    "A CrewAI Flow with two crews and a gate at every handoff": "Flow של CrewAI עם שני צוותים ושער אימות בכל מעבר",
    "Python tools do the computing. If a gate fails, the run stops before anything half-built reaches the app.":
        "כלי Python מבצעים את החישובים. אם שער אימות נכשל, ההרצה נעצרת לפני שמשהו חצי גמור מגיע לאפליקציה.",
    "Input": "קלט",
    "Raw CSV": "CSV גולמי",
    "{n} rows": "{n} שורות",
    "Crew 1": "צוות 1",
    "Data Analyst": "אנליסט נתונים",
    "Data Validator": "בודק נתונים",
    "Contract Author": "כותב החוזה",
    "Insights Analyst": "אנליסט תובנות",
    "Crew 2": "צוות 2",
    "Data Scientist": "מדען נתונים",
    "Feature Analyst": "אנליסט משתנים",
    "Model Evaluator": "מעריך המודל",
    "Model Card": "כרטיס המודל",
    "App": "אפליקציה",
    "{a}/{b} gates": "{a}/{b} שערים",
    "See it on {n} visits the model never saw": "לראות את זה על {n} ביקורים שהמודל לא ראה מעולם",
    "Open the dashboard, filter by audience, and follow a single visit from its click trail to the message the store "
    "would send.":
        "פותחים את לוח הבקרה, מסננים לפי קהל, ועוקבים אחרי ביקור אחד ממסלול הקליקים שלו ועד ההודעה שהחנות "
        "הייתה שולחת.",
    "Meet the agents": "הכירו את הסוכנים",
    "ShopIntent AI · AI Developer course final project · built with CrewAI and Streamlit":
        "ShopIntent AI · פרויקט גמר בקורס AI Developer · נבנה עם CrewAI ו-Streamlit",
    "Data:": "נתונים:",
    "Source on GitHub": "קוד המקור ב-GitHub",

    # ---------------------------------------------------------------- visit simulation
    "returning visitor": "גולש חוזר",
    "new visitor": "גולש חדש",
    "visitor": "גולש",
    "All visitors": "כל הגולשים",
    "Returning visitors": "גולשים חוזרים",
    "New visitors": "גולשים חדשים",
    "Product browsing": "גלישה בעמודי מוצר",
    "Exit rate of pages viewed": "שיעור היציאה של העמודים שנצפו",
    "Bounce rate of pages viewed": "שיעור הנטישה של העמודים שנצפו",
    "Month of the visit": "חודש הביקור",
    "Visitor type": "סוג הגולש",
    "Account & admin pages": "עמודי חשבון וניהול",
    "Information pages": "עמודי מידע",
    "Holiday proximity": "קרבה לחג",
    "Traffic source": "מקור התנועה",
    "Weekend visit": "ביקור בסוף שבוע",
    "Product pages": "עמודי מוצר",
    "Time on product pages": "זמן בעמודי מוצר",
    "Exit rate · lower is better": "שיעור יציאה · נמוך יותר עדיף",
    "Bounce rate · lower is better": "שיעור נטישה · נמוך יותר עדיף",
    "{v} min": "{v} דק׳",
    "{p} pages, {m} min (typical {tp} pages, {tm} min)": "{p} עמודים, {m} דק׳ (בדרך כלל {tp} עמודים, {tm} דק׳)",
    "{p} pages (typical {tp})": "{p} עמודים (בדרך כלל {tp})",
    "{v} (typical {tv})": "{v} (בדרך כלל {tv})",
    "{m} (most common: {tm})": "{m} (הנפוץ ביותר: {tm})",
    "Close to a holiday": "סמוך לחג",
    "Not near a holiday": "לא סמוך לחג",
    "Yes": "כן",
    "No": "לא",
    "Source #{n}": "מקור #{n}",
    "Simulation mode · completed visits": "מצב סימולציה · ביקורים שהסתיימו",
    "Replay a visit the model never saw, see how likely it is to end in a purchase, and whether the store should "
    "step in.":
        "הרצה חוזרת של ביקור שהמודל לא ראה מעולם: מה הסיכוי שהוא יסתיים ברכישה, והאם החנות צריכה להתערב.",
    "unseen test visits": "ביקורי מבחן שהמודל לא ראה",
    "of visits end in a purchase": "מהביקורים מסתיימים ברכישה",
    "ROC-AUC on test data": "ROC-AUC על נתוני המבחן",
    "uses of PageValues": "שימושים ב-PageValues",
    "Pick a visit": "בחירת ביקור",
    "Visit number": "מספר ביקור",
    "Visits from the held-out test set. The model never saw them during training.":
        "ביקורים מסט המבחן. המודל לא ראה אותם בזמן האימון.",
    "Replay a random visit": "ביקור אקראי",
    "This visit doesn't match the visitor filter. Showing it anyway.":
        "הביקור הזה לא מתאים לסינון לפי סוג גולש, אבל הוא מוצג בכל זאת.",
    "What the visitor did": "מה הגולש עשה",
    "on a weekend": "בסוף שבוע",
    "close to a holiday": "סמוך לחג",
    " and ": " ו",
    "A <b>{who}</b> spent <b>{m} minutes</b> on the store in <b>{month}</b>{when}, viewing <b>{p} pages</b>, "
    "<b>{pr}</b> of them product pages.":
        "<b>{who}</b> בילה <b>{m} דקות</b> בחנות ב<b>{month}</b>{when}, וצפה ב-<b>{p} עמודים</b>, "
        "מתוכם <b>{pr}</b> עמודי מוצר.",
    "Account & admin": "חשבון וניהול",
    "Information": "מידע",
    "No time recorded": "לא נרשם זמן",
    "Typical non-buyer": "מי שלא קנה, בדרך כלל",
    "Typical buyer": "קונה, בדרך כלל",
    "This visit": "הביקור הזה",
    "Compared with other visitors": "בהשוואה לגולשים אחרים",
    "Purchase probability": "הסתברות רכישה",
    "the average visitor's chance": "מהסיכוי של גולש ממוצע",
    "same as the average visitor": "כמו גולש ממוצע",
    "{x}× lower": "נמוך פי {x}",
    "than the average visitor": "מגולש ממוצע",
    "chance this visit ends in a purchase": "הסיכוי שהביקור הזה יסתיים ברכישה",
    "of test visits in this segment actually bought": "מביקורי המבחן בפלח הזה קנו בפועל",
    "Why the model thinks so": "למה המודל חושב כך",
    "Each factor was swapped for a typical visitor's value and the visit re-scored. Green raised the purchase "
    "probability, red lowered it.":
        "כל גורם הוחלף בערך של גולש טיפוסי, והביקור קיבל ציון מחדש. ירוק העלה את הסתברות הרכישה, ואדום הוריד אותה.",
    "Recommended action": "הפעולה המומלצת",
    "<b>Decision rule</b>, fixed before training:": "<b>כלל ההחלטה</b>, שנקבע לפני האימון:",
    "from {hi}: likely buyer": "מ-{hi} ומעלה: קונה צפוי",
    "no action": "ללא פעולה",
    "from {lo} to {hi}: hesitant": "בין {lo} ל-{hi}: מתלבט",
    "coupon if returning, chat if new": "קופון לגולש חוזר, צ'אט לגולש חדש",
    "below {lo}: unlikely": "מתחת ל-{lo}: לא צפוי לקנות",
    "What the visitor would see · written by the intervention agent": "מה הגולש היה רואה · נכתב על ידי סוכן ההתערבות",
    "The rule above already decided the action. The agent only writes the wording; the discount and code come from "
    "config and are checked before anything is shown. The store writes to its visitors in English, so the message "
    "is in English.":
        "הכלל שלמעלה כבר קבע את הפעולה. הסוכן רק כותב את הנוסח; ההנחה והקוד מגיעים מקובץ התצורה ונבדקים לפני "
        "שמשהו מוצג. החנות פונה לגולשים שלה באנגלית, ולכן ההודעה באנגלית.",
    "Write the message": "כתיבת ההודעה",
    "The agent is writing...": "הסוכן כותב...",
    "{n} AI-written messages left in this session": "נשארו {n} הודעות שנכתבות ב-AI בחלון הזה",
    "Agent · {model} · {s}s · passed the gate": "סוכן · {model} · {s} שניות · עבר את שער האימות",
    "Fallback template": "תבנית גיבוי",
    "Fallback template shown because {why}. This public demo caps AI calls to protect the API credit; the rule's "
    "decision is the same either way.":
        "מוצגת תבנית הגיבוי כי {why}. ההדגמה הציבורית מגבילה את הפניות ל-AI כדי לשמור על קרדיט ה-API; ההחלטה "
        "של הכלל זהה בכל מקרה.",
    "this session already used its {n} AI-written messages": "בחלון הזה כבר נוצלו כל {n} ההודעות שנכתבות ב-AI",
    "the app's daily limit of {n} AI-written messages was reached": "הגענו למכסה היומית של האפליקציה, {n} הודעות שנכתבות ב-AI",
    "Why the fallback was used:": "למה נעשה שימוש בתבנית הגיבוי:",
    "What-if lab · change the visit, watch the decision": "מעבדת „מה אם” · משנים את הביקור ורואים את ההחלטה",
    "Product pages viewed": "עמודי מוצר שנצפו",
    "Minutes on product pages": "דקות בעמודי מוצר",
    "Exit rate of pages viewed (%)": "שיעור היציאה של העמודים שנצפו (%)",
    "Lower means the visitor stayed on pages that rarely end a visit.":
        "ערך נמוך יותר אומר שהגולש שהה בעמודים שבהם ביקורים מסתיימים לעיתים רחוקות.",
    "Reset to the real visit": "חזרה לביקור האמיתי",
    "decision changed": "ההחלטה השתנתה",
    "Real visit": "הביקור האמיתי",
    "What-if": "מה אם",
    "Action the rule would take for this version of the visit": "הפעולה שהכלל היה נוקט בגרסה הזאת של הביקור",
    "Check the model": "בדיקת המודל",
    "Reveal what this visitor actually did": "לחשוף מה הגולש הזה עשה בפועל",
    "This visitor **bought**.": "הגולש הזה **קנה**.",
    "This visitor **left without buying**.": "הגולש הזה **עזב בלי לקנות**.",

    # ---------------------------------------------------------------- session explorer
    "Dashboard · held-out test set": "לוח בקרה · סט המבחן",
    "Filter the scored visits, sort by probability, export the list for a campaign, or open any visit in the "
    "simulation.":
        "סינון הביקורים שקיבלו ציון, מיון לפי הסתברות, ייצוא הרשימה לקמפיין, או פתיחה של כל ביקור בסימולציה.",
    "All": "הכול",
    "Did not buy": "לא קנו",
    "Nothing selected in a filter means no filter.": "מסנן שלא נבחר בו דבר פירושו שאין סינון.",
    "Visits shown": "ביקורים מוצגים",
    "of {n} test visits": "מתוך {n} ביקורי מבחן",
    "Mean probability": "הסתברות ממוצעת",
    "predicted": "חזויה",
    "{n} visits": "{n} ביקורים",
    "Coupons · chats": "קופונים · צ'אטים",
    "actions the rule takes": "פעולות שהכלל נוקט",
    "Click a row to select it. Sorted by purchase probability, highest first.":
        "לחיצה על שורה בוחרת אותה. הרשימה ממוינת לפי הסתברות הרכישה, מהגבוהה לנמוכה.",
    "Export CSV": "ייצוא ל-CSV",
    "Minutes": "דקות",
    "Exit rate %": "שיעור יציאה %",
    "**Visit #{n}** · {who} in {month} · probability **{p}** · {seg} · {act}":
        "**ביקור #{n}** · {who} ב{month} · הסתברות **{p}** · {seg} · {act}",

    # ---------------------------------------------------------------- customer insights
    "eda_stats.json not found. Run `python -m src.flow` first.":
        "הקובץ eda_stats.json לא נמצא. יש להריץ קודם את `python -m src.flow`.",
    "Traffic source {n}": "מקור תנועה {n}",
    "Other visitors": "גולשים אחרים",
    "Not close to a holiday": "לא סמוך לחג",
    "Analysis · Data Analyst crew": "ניתוח · צוות אנליסט הנתונים",
    "What separates the {b} buyers from the other {o} visits. Every number is computed by Python from the clean "
    "data. The agent only writes the findings, and the gate traces every number it uses back to these facts.":
        "מה מבדיל בין {b} הקונים לבין {o} הביקורים האחרים. כל מספר מחושב ב-Python מתוך הנתונים הנקיים. הסוכן רק "
        "כותב את הממצאים, ושער האימות מוודא שכל מספר שהוא משתמש בו מגיע מהעובדות האלה.",
    "Sessions": "ביקורים",
    "{n} columns, one year, one store": "{n} עמודות, שנה אחת, חנות אחת",
    "{n} buyers": "{n} קונים",
    "Best month": "החודש הטוב ביותר",
    "Weakest month": "החודש החלש ביותר",
    "{r} buy · {n} visits": "{r} קונים · {n} ביקורים",
    "Group": "קבוצה",
    "When visitors buy": "מתי גולשים קונים",
    "purchase rate by month · dashed line = overall {r}": "שיעור הרכישה לפי חודש · הקו המקווקו = השיעור הכללי, {r}",
    "Top: purchase rate, faded below the overall rate. Bottom: how many sessions each month had. January and April "
    "are not in the data.":
        "למעלה: שיעור הרכישה, בצבע דהוי כשהוא נמוך מהשיעור הכללי. למטה: כמה ביקורים היו בכל חודש. ינואר ואפריל "
        "לא מופיעים בנתונים.",
    "Who buys": "מי קונה",
    "purchase rate by visitor type": "שיעור הרכישה לפי סוג גולש",
    "Weekend and holidays": "סופי שבוע וחגים",
    "purchase rate": "שיעור רכישה",
    "Visits close to a holiday convert far less: people browse for gifts early and buy later.":
        "ביקורים סמוך לחג מסתיימים ברכישה הרבה פחות: אנשים מחפשים מתנות מוקדם וקונים מאוחר יותר.",
    "Traffic sources": "מקורות תנועה",
    "top 5 by volume · purchase rate": "חמשת המקורות הגדולים · שיעור רכישה",
    "Buyers vs non-buyers": "קונים מול מי שלא קנו",
    "median per session": "חציון לביקור",
    "Signal": "מדד",
    "Buyer": "קונה",
    "Non-buyer": "לא קונה",
    "Ratio": "יחס",
    "Account & admin pages viewed": "עמודי חשבון וניהול שנצפו",
    "Information pages viewed": "עמודי מידע שנצפו",
    "Used by the main model": "בשימוש המודל הראשי",
    "Leaks the answer (excluded)": "מסגיר את התשובה (הוצא)",
    "Which signals move with buying": "אילו מדדים נעים יחד עם רכישה",
    "Pearson r with Revenue · PageValues shown but excluded from the main model":
        "מתאם פירסון עם Revenue · PageValues מוצג, אבל הוצא מהמודל הראשי",
    "Correlation with a purchase": "מתאם עם רכישה",
    "Feature": "משתנה",
    "PageValues is computed from the pages that led to a purchase, so it already contains the answer. Negative bars "
    "(exit and bounce rates) mean higher values go with fewer purchases.":
        "PageValues מחושב מהעמודים שהובילו לרכישה, ולכן הוא כבר מכיל את התשובה. עמודות שליליות (שיעורי יציאה "
        "ונטישה) פירושן שערכים גבוהים יותר הולכים יחד עם פחות רכישות.",
    "Findings": "ממצאים",
    "written by the Insights Analyst agent · every number traced by the gate":
        "נכתבו על ידי סוכן אנליסט התובנות · שער האימות בדק כל מספר",
    "reused draft · stats unchanged": "טיוטה קיימת · הנתונים לא השתנו",
    "The agent writes its findings in English; they are shown exactly as written and checked by the gate.":
        "הסוכן כותב את הממצאים שלו באנגלית; הם מוצגים בדיוק כפי שנכתבו ונבדקו בשער האימות.",
    "INSIGHT {k}": "תובנה {k}",
    "Caveats the agent added": "הסתייגויות שהסוכן הוסיף",
    "insights.json not found. Run `python -m src.flow`.": "הקובץ insights.json לא נמצא. יש להריץ את `python -m src.flow`.",
    "Download the full EDA report (HTML)": "הורדת דוח ה-EDA המלא (HTML)",

    # ---------------------------------------------------------------- cohort compare
    "New vs returning": "חדשים מול חוזרים",
    "Weekday vs weekend": "יום חול מול סוף שבוע",
    "May vs November": "מאי מול נובמבר",
    "Hesitant: new vs returning": "מתלבטים: חדשים מול חוזרים",
    "likely buyers": "קונים צפויים",
    "hesitant visitors": "מתלבטים",
    "unlikely to buy": "לא צפויים לקנות",
    "weekdays": "ימי חול",
    "weekends": "סופי שבוע",
    "bought": "קנו",
    "did not buy": "לא קנו",
    "all test visits": "כל ביקורי המבחן",
    "Cohort {s}": "קבוצה {s}",
    "Analysis · held-out test set": "ניתוח · סט המבחן",
    "Put two audiences side by side: how they behave, what the model predicts for them, what the fixed rule does "
    "with them, and how their visits really ended.":
        "שני קהלים זה לצד זה: איך הם מתנהגים, מה המודל חוזה עבורם, מה הכלל הקבוע עושה איתם, ואיך הביקורים שלהם "
        "הסתיימו בפועל.",
    "Start from a preset": "התחלה מהשוואה מוכנה",
    "Nothing selected in a filter means no filter. Every number below is computed from the held-out test visits.":
        "מסנן שלא נבחר בו דבר פירושו שאין סינון. כל המספרים למטה מחושבים מביקורי סט המבחן.",
    "Swap A ⇄ B": "החלפה A ⇄ B",
    "Cohort {s} has no visits. Loosen its filters to compare.":
        "בקבוצה {s} אין ביקורים. כדי להשוות, צריך לרכך את המסננים שלה.",
    "{n} visits belong to both cohorts, so the comparison partly compares a group with itself.":
        "{n} ביקורים שייכים לשתי הקבוצות, ולכן ההשוואה משווה בחלקה קבוצה לעצמה.",
    "Cohort {s} has only {n} visits. Treat its rates as rough.":
        "בקבוצה {s} יש רק {n} ביקורים, ולכן השיעורים שלה הם הערכה גסה בלבד.",
    "visits · {p} of the test set": "ביקורים · {p} מסט המבחן",
    "Rule acts on": "הכלל פועל על",
    "coupon or chat": "קופון או צ'אט",
    "Is the gap real?": "האם הפער אמיתי?",
    "Not clear": "לא ברור",
    "split by outcome, no test": "חלוקה לפי התוצאה, ללא מבחן",
    "product pages viewed": "עמודי המוצר שנצפו",
    "median": "חציון",
    "minutes on the site": "הדקות באתר",
    "seconds per product page": "השניות לעמוד מוצר",
    "exit rate": "שיעור היציאה",
    "mean": "ממוצע",
    "bounce rate": "שיעור הנטישה",
    "These cohorts are split by outcome, so their purchase rates are fixed by definition. Use the rest of the page "
    "to see how buyers and non-buyers differ.":
        "הקבוצות האלה מחולקות לפי התוצאה, ולכן שיעורי הרכישה שלהן קבועים מעצם ההגדרה. שאר העמוד מראה במה קונים "
        "שונים ממי שלא קנו.",
    "Both cohorts bought at the same rate, <b>{r}</b>.": "שתי הקבוצות קנו באותו שיעור, <b>{r}</b>.",
    "a gap this size is very unlikely to be chance": "סביר מאוד שפער בגודל כזה אינו מקרי",
    "a gap this size is unlikely to be chance": "סביר שפער בגודל כזה אינו מקרי",
    "with cohorts this size, a gap like this could be chance": "בקבוצות בגודל הזה, פער כזה יכול להיות מקרי",
    "{hi} bought more often: <b>{rh}</b> vs <b>{rl}</b> for {lo}, {g} points apart. Statistically, {verdict} ({p}).":
        "{hi} קנתה יותר: <b>{rh}</b> לעומת <b>{rl}</b> ב{lo}, פער של {g} נקודות. מבחינה סטטיסטית, {verdict} ({p}).",
    "The model expected <b>{pa}</b> for A and <b>{pb}</b> for B; the actual rates were {ra} and {rb}.":
        "המודל צפה <b>{pa}</b> לקבוצה A ו-<b>{pb}</b> לקבוצה B; השיעורים בפועל היו {ra} ו-{rb}.",
    "The rule acts on <b>{aa}</b> of A ({ac} coupons, {ah} chats) and <b>{ba}</b> of B ({bc} coupons, {bh} chats).":
        "הכלל פועל על <b>{aa}</b> מקבוצה A ({ac} קופונים, {ah} צ'אטים) ועל <b>{ba}</b> מקבוצה B "
        "({bc} קופונים, {bh} צ'אטים).",
    "The biggest behavior gap is in <b>{name}</b>: {stat} {big} for {more} vs {small} for {other} ({how}).":
        "הפער ההתנהגותי הגדול ביותר הוא ב<b>{name}</b>: {stat} של {big} ב{more} לעומת {small} ב{other} ({how}).",
    "Key differences": "ההבדלים העיקריים",
    "written by code from the numbers below · no AI": "נכתב בקוד מתוך המספרים שלמטה · ללא AI",
    "Outcome & prediction": "תוצאה וחיזוי",
    "recorded outcome": "התוצאה שתועדה",
    "Predicted probability": "הסתברות חזויה",
    "mean, main model": "ממוצע, המודל הראשי",
    "Segments": "פלחים",
    "What the rule does": "מה הכלל עושה",
    "Any action": "פעולה כלשהי",
    "Behavior": "התנהגות",
    "median per visit": "חציון לביקור",
    "Minutes on site": "דקות באתר",
    "Seconds per product page": "שניות לעמוד מוצר",
    "Exit rate": "שיעור יציאה",
    "mean, %": "ממוצע, %",
    "Bounce rate": "שיעור נטישה",
    "Who they are": "מי הם",
    "share": "חלק",
    "Weekend visits": "ביקורים בסוף שבוע",
    "Side by side": "זה לצד זה",
    "the higher value is highlighted in its cohort's color · difference is B vs A":
        "הערך הגבוה מודגש בצבע של הקבוצה שלו · ההפרש הוא B לעומת A",
    "Metric": "מדד",
    "Difference": "הפרש",
    "Export comparison (CSV)": "ייצוא ההשוואה (CSV)",
    "Share of the cohort": "חלק מהקבוצה",
    "Cohort": "קבוצה",
    "From": "החל מ-",
    "Where the probabilities fall": "איפה ההסתברויות נופלות",
    "share of each cohort per 5-point band · dashed = fixed thresholds":
        "החלק של כל קבוצה בכל טווח של 5 נקודות · מקווקו = הספים הקבועים",
    "Decision": "החלטה",
    "What the rule decides": "מה הכלל מחליט",
    "share of each cohort by decision": "החלק של כל קבוצה לפי ההחלטה",
    "Account pages": "עמודי חשבון",
    "Info pages": "עמודי מידע",
    "Total time on site": "זמן כולל באתר",
    "Closeness to a holiday": "קרבה לחג",
    "Index vs all test visits (100 = average)": "מדד ביחס לכל ביקורי המבחן (100 = ממוצע)",
    "Index": "מדד",
    "Mean": "ממוצע",
    "Behavior profile": "פרופיל התנהגות",
    "mean of each behavior as an index · 100 = the average test visit":
        "הממוצע של כל התנהגות כמדד · 100 = ביקור מבחן ממוצע",
    "Read across a row: the further apart the two dots, the more the cohorts differ on that behavior. Means are used "
    "here so small cohorts stay comparable; the table above uses medians for pages and time.":
        "קוראים לאורך כל שורה: ככל ששתי הנקודות רחוקות יותר זו מזו, כך הקבוצות שונות יותר בהתנהגות הזאת. כאן "
        "משתמשים בממוצעים כדי שגם קבוצות קטנות יישארו ברות השוואה; הטבלה שלמעלה משתמשת בחציון לעמודים ולזמן.",

    # ---------------------------------------------------------------- model performance
    "evaluation.json not found. Run `python -m src.flow` first.":
        "הקובץ evaluation.json לא נמצא. יש להריץ קודם את `python -m src.flow`.",
    "Main model (no PageValues)": "המודל הראשי (ללא PageValues)",
    "Comparison (with PageValues)": "מודל ההשוואה (עם PageValues)",
    "Analysis · Data Scientist crew": "ניתוח · צוות מדען הנתונים",
    "{algo} chosen on validation PR-AUC, scored once on {n} test visits. The PageValues model is shown only to "
    "measure what the leak is worth. It is never used for a decision.":
        "המודל {algo} נבחר לפי PR-AUC על סט האימות, ונבחן פעם אחת בלבד על {n} ביקורי מבחן. המודל עם PageValues "
        "מוצג רק כדי למדוד כמה הזליגה שווה. הוא אף פעם לא משמש להחלטה.",
    "{x}× the random {b}": "פי {x} מהניחוש האקראי, {b}",
    "0.5 = random ranking": "0.5 = דירוג אקראי",
    "Brier score": "ציון Brier",
    "lower is better · calibration + sharpness": "נמוך יותר עדיף · כיול וחדות",
    "Leak worth": "שווי הזליגה",
    "PR-AUC with PageValues ({v})": "PR-AUC עם PageValues ({v})",
    "Threshold checks": "בדיקות הספים",
    "passed on validation": "עברו על סט האימות",
    "Ranking quality": "איכות הדירוג",
    "Business lift": "תועלת עסקית",
    "Calibration & segments": "כיול ופלחים",
    "Feature importance": "חשיבות משתנים",
    "Model selection": "בחירת המודל",
    "Model card": "כרטיס המודל",
    "Top {a}–{b}%": "{a}%–{b}% העליונים",
    "Lift by decile": "שיפור לפי עשירון",
    "test visits ranked by predicted probability, in 10 equal groups":
        "ביקורי המבחן מדורגים לפי ההסתברות החזויה, ב-10 קבוצות שוות",
    "Decile (1 = highest scores)": "עשירון (1 = הציונים הגבוהים ביותר)",
    "Lift vs random": "שיפור לעומת ניחוש אקראי",
    "Lift": "שיפור",
    "The top 10% of visits by score buy <b>{x}×</b> as often as a random visit, and the top 20% hold <b>{s}</b> of "
    "all buyers. Dashed line: no better than random.":
        "10% הביקורים עם הציון הגבוה ביותר קונים פי <b>{x}</b> מביקור אקראי, ו-20% העליונים מכילים <b>{s}</b> מכל "
        "הקונים. הקו המקווקו: לא טוב יותר מניחוש אקראי.",
    "Segment × outcome": "פלח × תוצאה",
    "test visits · what each segment actually did": "ביקורי מבחן · מה כל פלח עשה בפועל",
    "Share of segment": "חלק מהפלח",
    "Darker = larger share of the segment. Read across a row: a segment's visits split by what happened.":
        "כהה יותר = חלק גדול יותר מהפלח. קוראים לאורך כל שורה: הביקורים של פלח מחולקים לפי מה שקרה.",
    "Precision–recall": "דיוק–כיסוי",
    "how clean the flagged list is at each recall": "עד כמה הרשימה המסומנת נקייה בכל רמת כיסוי",
    "Recall · share of buyers found": "כיסוי (Recall) · חלק הקונים שנמצאו",
    "Precision · share of flagged who buy": "דיוק (Precision) · חלק המסומנים שקונים",
    "Dashed line: random guessing ({b}, the purchase rate). PR-AUC is the area under each curve.":
        "הקו המקווקו: ניחוש אקראי ({b}, שיעור הרכישה). PR-AUC הוא השטח מתחת לכל עקומה.",
    "true-positive rate against false-positive rate": "שיעור החיוביים האמיתיים מול שיעור החיוביים הכוזבים",
    "False-positive rate": "שיעור חיוביים כוזבים",
    "True-positive rate": "שיעור חיוביים אמיתיים",
    "ROC-AUC {m} for the main model, {c} with PageValues.": "ROC-AUC של {m} במודל הראשי, ו-{c} עם PageValues.",
    "Predicted purchase probability": "הסתברות רכישה חזויה",
    "hesitant from {v}": "מתלבט מ-{v}",
    "buyer from {v}": "קונה צפוי מ-{v}",
    "Score distribution": "התפלגות הציונים",
    "test visits by predicted probability, split by what actually happened":
        "ביקורי המבחן לפי ההסתברות החזויה, מחולקים לפי מה שקרה בפועל",
    "The fixed thresholds split the visits into the three segments. Many buyers sit in the hesitant band: the group "
    "where an intervention can still change the outcome.":
        "הספים הקבועים מחלקים את הביקורים לשלושת הפלחים. קונים רבים נמצאים בטווח המתלבטים: הקבוצה שבה התערבות "
        "עדיין יכולה לשנות את התוצאה.",
    "Calibration": "כיול",
    "test visits in 10 equal groups by score": "ביקורי המבחן ב-10 קבוצות שוות לפי הציון",
    "On the dashed diagonal, a predicted 30% means 30 of 100 such visitors buy.":
        "על האלכסון המקווקו, חיזוי של 30% פירושו ש-30 מתוך 100 גולשים כאלה קונים.",
    "Segments on validation and test": "פלחים בסט האימות ובסט המבחן",
    "the thresholds were checked on validation only": "הספים נבדקו על סט האימות בלבד",
    "Validation": "אימות",
    "Test": "מבחן",
    "By visitor type": "לפי סוג גולש",
    "test set": "סט המבחן",
    "Share hesitant": "חלק המתלבטים",
    "Original feature": "משתנה מקורי",
    "Engineered feature": "משתנה מהונדס",
    "depends on the value": "תלוי בערך",
    "higher → more likely to buy": "ערך גבוה יותר ← סיכוי גבוה יותר לקנות",
    "higher → less likely to buy": "ערך גבוה יותר ← סיכוי נמוך יותר לקנות",
    "Drop in PR-AUC": "הירידה ב-PR-AUC",
    "Importance": "חשיבות",
    "Effect": "השפעה",
    "Permutation importance": "חשיבות לפי ערבוב (Permutation)",
    "drop in validation PR-AUC when a feature is shuffled · {n} repeats":
        "הירידה ב-PR-AUC על סט האימות כשמערבבים משתנה · {n} חזרות",
    "Thin lines show ± one standard deviation over the repeats. Bars near zero, or crossing it, add nothing "
    "measurable on validation.":
        "הקווים הדקים מראים סטיית תקן אחת לכל כיוון על פני החזרות. עמודות שקרובות לאפס, או חוצות אותו, לא תורמות "
        "שום דבר מדיד על סט האימות.",
    "What the top features mean": "מה המשתנים המובילים אומרים",
    "Feature Analyst agent": "סוכן אנליסט המשתנים",
    "Algorithm selection": "בחירת האלגוריתם",
    "on validation · selection metric: {m}": "על סט האימות · מדד הבחירה: {m}",
    "Selected": "נבחר",
    "Test set · main vs comparison": "סט המבחן · המודל הראשי מול מודל ההשוואה",
    "scored once, after selection": "נבחן פעם אחת, אחרי הבחירה",
    "Metrics at 0.5 are shown for reference only. The app does not use 0.5 as a cut-off; the decision uses the fixed "
    "segments.":
        "המדדים בסף 0.5 מוצגים לעיון בלבד. האפליקציה לא משתמשת ב-0.5 כנקודת חיתוך; ההחלטה מתבססת על הפלחים "
        "הקבועים.",
    "Interpretation": "פרשנות",
    "Model Evaluator agent · the recommendation itself is fixed by a code rule":
        "סוכן מעריך המודל · ההמלצה עצמה נקבעת על ידי כלל בקוד",
    "✓ Keep the main model": "✓ להשאיר את המודל הראשי",
    "Investigate": "לבדוק",
    "Next steps the agent suggests": "הצעדים הבאים שהסוכן מציע",
    "The model card is written in English, the language of the project's documentation.":
        "כרטיס המודל כתוב באנגלית, שפת התיעוד של הפרויקט.",
    "model_card.md not found. Run `python -m src.flow`.": "הקובץ model_card.md לא נמצא. יש להריץ את `python -m src.flow`.",

    # ---------------------------------------------------------------- agents & pipeline
    "Verdict must equal the tools' verdict, one explanation per cleaning action, every number traced.":
        "פסק הדין חייב להיות זהה לפסק הדין של הכלים, הסבר אחד לכל פעולת ניקוי, וכל מספר ניתן למעקב.",
    "Machine-checked part of the contract unchanged; every column documented; PageValues and target described right.":
        "החלק של החוזה שנבדק במכונה לא שונה; כל עמודה מתועדת; PageValues ומשתנה המטרה מתוארים נכון.",
    "Every number traced to the EDA facts; PageValues kept out; invented numbers rejected.":
        "כל מספר ניתן למעקב עד עובדות ה-EDA; PageValues נשאר בחוץ; מספרים מומצאים נפסלים.",
    "Importance reproducible; top-5 order, engineered verdicts and directions match the code.":
        "החשיבות ניתנת לשחזור; סדר חמשת המובילים, ההכרעות על משתנים מהונדסים והכיוונים תואמים לקוד.",
    "Recommendation fixed by a code rule; never claims the thresholds were tuned; numbers traced.":
        "ההמלצה נקבעת בכלל בקוד; לעולם לא טוען שהספים כוונו; כל המספרים ניתנים למעקב.",
    "All brief sections present; quotes the main model's PR-AUC, never the PageValues one.":
        "כל הסעיפים הנדרשים קיימים; מצטט את ה-PR-AUC של המודל הראשי, ולעולם לא את זה של PageValues.",
    "Acts only after the rule; refuses buyer/unlikely visits; discount and code fixed by config.":
        "פועל רק אחרי הכלל; מסרב לביקורים של קונים צפויים או של לא צפויים לקנות; ההנחה והקוד קבועים בתצורה.",
    "Data Analyst crew": "צוות אנליסט הנתונים",
    "Data Scientist crew": "צוות מדען הנתונים",
    "In the app": "באפליקציה",
    "Intervention": "התערבות",
    "visit + rule decision": "ביקור + החלטת הכלל",
    "Pipeline · CrewAI Flow": "תהליך העיבוד · CrewAI Flow",
    "Python tools do all the computing. Each agent explains or writes, and has a contract, a validation gate and a "
    "fallback. No agent can change the model, the thresholds or the rule.":
        "כלי Python מבצעים את כל החישובים. כל סוכן מסביר או כותב, ולכל אחד יש חוזה, שער אימות ותבנית גיבוי. אף סוכן "
        "לא יכול לשנות את המודל, את הספים או את הכלל.",
    "Success": "הצליחה",
    "Failed": "נכשלה",
    "Last run": "ההרצה האחרונה",
    "recorded run": "הרצה מתועדת",
    "no run found": "לא נמצאה הרצה",
    "Steps": "שלבים",
    "{n} s in total": "{n} שניות בסך הכול",
    "Gates passed": "שערים שעברו",
    "each blocks the next stage on failure": "כל שער עוצר את השלב הבא אם הוא נכשל",
    "3 analyst · 3 scientist · 1 in the app": "3 אנליסט · 3 מדען נתונים · 1 באפליקציה",
    "Written by the LLM": "נכתבו על ידי מודל השפה",
    "the rest use their checked fallback": "השאר משתמשים בתבנית הגיבוי שנבדקה",
    "Clean + contract": "ניקוי + חוזה",
    "Train + evaluate": "אימון + הערכה",
    "Ready to serve": "מוכן לשימוש",
    "passed": "עבר",
    "FAILED": "נכשל",
    "not run": "לא הורץ",
    "The Flow": "ה-Flow",
    "hover any step for its timing and what the gate checked · a failed gate stops the run":
        "ריחוף מעל שלב מציג את משך הזמן שלו ומה השער בדק · שער שנכשל עוצר את ההרצה",
    "tool": "כלי",
    "gate": "שער",
    "No Flow run recorded yet. Run `python -m src.flow` to record one; the agent outputs below come from the "
    "committed artifacts.":
        "עדיין לא תועדה הרצה של ה-Flow. אפשר להריץ את `python -m src.flow` כדי לתעד אחת; פלטי הסוכנים שלמטה "
        "מגיעים מהתוצרים השמורים במאגר.",
    "Showing the last successful Flow run, recorded when the artifacts below were produced "
    "(`artifacts/flow_last_run.json`). Run `python -m src.flow` locally for a fresh run.":
        "מוצגת ההרצה המוצלחת האחרונה של ה-Flow, שתועדה כשהתוצרים שלמטה נוצרו (`artifacts/flow_last_run.json`). "
        "להרצה חדשה, אפשר להריץ מקומית את `python -m src.flow`.",
    "The agents": "הסוכנים",
    "input → output · what the gate checks · where the text came from":
        "קלט ← פלט · מה השער בודק · מאיפה הטקסט הגיע",
    "gate passed": "השער עבר",
    "gate failed": "השער נכשל",
    "gate: no local run": "שער: אין הרצה מקומית",
    "fallback": "גיבוי",
    "reused": "שימוש חוזר",
    "in": "קלט",
    "out": "פלט",
    "Agent outputs": "פלטי הסוכנים",
    "exactly what each agent wrote, after the gate": "בדיוק מה שכל סוכן כתב, אחרי שער האימות",
    "The agents write in English, the language of the project's documentation; their text is shown exactly as "
    "written.":
        "הסוכנים כותבים באנגלית, שפת התיעוד של הפרויקט; הטקסט שלהם מוצג בדיוק כפי שנכתב.",
    "Gate `{g}` · {w} · {s} s": "שער `{g}` · {w} · {s} שניות",
    "Download": "הורדה",
    "{f} not found. Run `python -m src.flow`.": "הקובץ {f} לא נמצא. יש להריץ את `python -m src.flow`.",
    "The Flow runs the agent on the first coupon visit and the first chat visit of the test set. Try it on any visit "
    "in the Visit simulation.":
        "ה-Flow מריץ את הסוכן על ביקור הקופון הראשון ועל ביקור הצ'אט הראשון בסט המבחן. אפשר לנסות אותו על כל ביקור "
        "בסימולציית הביקור.",
    "Agent · {model} · {s}s": "סוכן · {model} · {s} שניות",
    "test visit #{n}": "ביקור מבחן #{n}",
    "Run log": "יומן ההרצה",
    "every step with its timing and details": "כל שלב, עם משך הזמן והפרטים שלו",
    "Step": "שלב",
    "Passed": "עבר",
    "Seconds": "שניות",
    "Details": "פרטים",

    # ---------------------------------------------------------------- data & contract
    "data_quality.json or dataset_contract.json not found. Run `python -m src.flow` first.":
        "הקובץ data_quality.json או dataset_contract.json לא נמצא. יש להריץ קודם את `python -m src.flow`.",
    "Pipeline · Data Analyst crew": "תהליך העיבוד · צוות אנליסט הנתונים",
    "{ds}. The tools validate and clean the raw CSV and decide whether it is ready. The contract is the handoff the "
    "Data Scientist crew checks before training.":
        "{ds}. הכלים בודקים ומנקים את קובץ ה-CSV הגולמי ומחליטים אם הוא מוכן. החוזה הוא נקודת המסירה שצוות מדען "
        "הנתונים בודק לפני האימון.",
    "Verdict": "פסק דין",
    "Ready": "מוכן",
    "Not ready": "לא מוכן",
    "decided by the validation tools": "נקבע על ידי כלי הבדיקה",
    "Rows × columns": "שורות × עמודות",
    "one row per completed session": "שורה לכל ביקור שהסתיים",
    "Missing values": "ערכים חסרים",
    "across all columns": "בכל העמודות",
    "Identical rows": "שורות זהות",
    "kept: single-page bounces": "נשמרו: נטישות אחרי עמוד אחד",
    "imbalanced → stratified splits": "לא מאוזן ← חלוקה מרובדת",
    "Checks": "בדיקות",
    "contract checks, then data sanity checks": "בדיקות החוזה, ואחריהן בדיקות שפיות של הנתונים",
    "Cleaning actions": "פעולות ניקוי",
    "Stratified split": "חלוקה מרובדת",
    "seed {s}": "זרע {s}",
    "Train": "אימון",
    "Every split keeps the {r} purchase rate. Thresholds were checked on validation; test was used once.":
        "כל חלק שומר על שיעור הרכישה של {r}. הספים נבדקו על סט האימות; סט המבחן שימש פעם אחת בלבד.",
    "The checks and cleaning actions are written by the validation tools, and the reports by the agents, in English, "
    "the language of the project's documentation.":
        "הבדיקות ופעולות הניקוי נכתבות על ידי כלי הבדיקה, והדוחות על ידי הסוכנים, באנגלית, שפת התיעוד של הפרויקט.",
    "Data quality report": "דוח איכות הנתונים",
    "Data Validator agent": "סוכן בודק הנתונים",
    "FINDING {k}": "ממצא {k}",
    "Dataset contract": "חוזה הנתונים",
    "version {v} · documented by the Contract Author agent": "גרסה {v} · תועד על ידי סוכן כותב החוזה",
    "Excluded (leaks the answer)": "הוצא (מסגיר את התשובה)",
    "Column": "עמודה",
    "Role": "תפקיד",
    "Type": "סוג",
    "Range / values": "טווח / ערכים",
    "Meaning": "משמעות",
    "How to use": "איך להשתמש",
    "{n} codes ({a}–{b})": "{n} קודים ({a}–{b})",
    "Search columns": "חיפוש עמודות",
    "e.g. duration, rate, visitor": "למשל duration, rate, visitor",
    "All roles": "כל התפקידים",
    "Assumptions and constraints in the contract": "הנחות ומגבלות בחוזה",

    # ---------------------------------------------------------------- overview
    "Dashboard · Overview": "לוח בקרה · סקירה כללית",
    "{n} completed visits the model never saw, scored and passed through the fixed rule. Use the filters to look at "
    "one audience; every number and chart below follows them.":
        "{n} ביקורים שהסתיימו ושהמודל לא ראה מעולם, אחרי שקיבלו ציון ועברו דרך הכלל הקבוע. אפשר להשתמש במסננים "
        "כדי להתמקד בקהל אחד; כל המספרים והתרשימים למטה מתעדכנים בהתאם.",
    "Visitor": "גולש",
    "Months": "חודשים",
    "All months": "כל החודשים",
    "Day": "יום",
    "Weekday": "יום חול",
    "Weekend": "סוף שבוע",
    "No test visits match these filters.": "אין ביקורי מבחן שמתאימים למסננים האלה.",
    "{v} pts": "{v} נק׳",
    "of all test visits": "מכל ביקורי המבחן",
    "held-out test set": "סט המבחן",
    "vs all test visits": "לעומת כל ביקורי המבחן",
    "actual": "בפועל",
    "Mean predicted": "ממוצע החיזוי",
    "gap to actual": "הפער מהשיעור בפועל",
    "{c} coupons · {h} chats": "{c} קופונים · {h} צ'אטים",
    "of buyers flagged in {p} of visits": "מהקונים מסומנים בתוך {p} מהביקורים",
    "{x}× lift": "שיפור פי {x}",
    "Left without buying": "עזבו בלי לקנות",
    "All visits": "כל הביקורים",
    "visit → model segment → action the rule takes → what the visitor actually did · hover a band":
        "ביקור ← פלח לפי המודל ← הפעולה שהכלל נוקט ← מה הגולש עשה בפועל · אפשר לרחף מעל פס",
    "Model segment": "פלח לפי המודל",
    "The rule acts on <b>{n}</b> visits ({p}). Among hesitant visits <b>{h}</b> bought without any help: enough "
    "intent to be worth a nudge, not so much that the nudge is wasted. Likely buyers (<b>{b}</b> bought) and "
    "unlikely visitors (<b>{u}</b>) are left alone.":
        "הכלל פועל על <b>{n}</b> ביקורים ({p}). מבין הביקורים המתלבטים, <b>{h}</b> קנו בלי שום עזרה: מספיק כוונה "
        "כדי שדחיפה תשתלם, אבל לא כל כך הרבה שהדחיפה תתבזבז. קונים צפויים (<b>{b}</b> קנו) וגולשים שלא צפויים "
        "לקנות (<b>{u}</b>) לא מוטרדים.",
    "No hesitant visits in this view.": "אין ביקורים מתלבטים בתצוגה הזאת.",
    "No action: leave the visit alone": "ללא פעולה: לא להפריע לביקור",
    "Coupon if returning": "קופון לגולש חוזר",
    "chat if new": "צ'אט לגולש חדש",
    "No action: save the budget": "ללא פעולה: לחסוך את התקציב",
    "visits · {p}": "ביקורים · {p}",
    "Model predicted (mean)": "חיזוי המודל (ממוצע)",
    "Cumulative gains": "רווח מצטבר",
    "visits sorted by predicted probability, highest first": "הביקורים ממוינים לפי ההסתברות החזויה, מהגבוהה לנמוכה",
    "Random": "אקראי",
    "Share of visits contacted": "שיעור הביקורים שפנו אליהם",
    "Share of buyers reached": "שיעור הקונים שהושגו",
    "Buyers": "קונים",
    "segments from {lo}: {r} of buyers": "פלחים מ-{lo} ומעלה: {r} מהקונים",
    "Model vs reality": "המודל מול המציאות",
    "by month · the two lines should move together": "לפי חודש · שני הקווים אמורים לנוע יחד",
    "Actual purchase rate": "שיעור הרכישה בפועל",
    "Mean predicted probability": "ההסתברות החזויה הממוצעת",
    "Month": "חודש",
    "Series": "סדרה",
    "Rate": "שיעור",
    "Intervention plan": "תוכנית ההתערבות",
    "what the rule does for each visitor type": "מה הכלל עושה לכל סוג גולש",
    "Only hesitant visits get an action: a coupon for returning visitors, a chat for new ones.":
        "רק ביקורים מתלבטים מקבלים פעולה: קופון לגולשים חוזרים, וצ'אט לגולשים חדשים.",
    "Top opportunities": "ההזדמנויות המובילות",
    "hesitant visits closest to buying · open any of them in the Session explorer":
        "הביקורים המתלבטים הקרובים ביותר לרכישה · אפשר לפתוח כל אחד מהם בסייר הביקורים",
    "Probability": "הסתברות",
    "Visit #": "ביקור #",
    "Campaign calculator": "מחשבון קמפיין",
    "what the plan could be worth on these visits, under your assumptions":
        "כמה התוכנית עשויה להיות שווה על הביקורים האלה, לפי ההנחות שלכם",
    "assumptions, not learned from data": "הנחות, לא משהו שנלמד מהנתונים",
    "Average order value": "שווי הזמנה ממוצע",
    "Your assumption, in your currency.": "ההנחה שלכם, במטבע שלכם.",
    "Coupon uplift (pts)": "השיפור מקופון (נק׳)",
    "Assumed rise in the purchase chance of a hesitant returning visitor who gets a coupon.":
        "העלייה המשוערת בסיכוי הרכישה של גולש חוזר מתלבט שמקבל קופון.",
    "Chat uplift (pts)": "השיפור מצ'אט (נק׳)",
    "Assumed rise in the purchase chance of a hesitant new visitor who is offered a chat.":
        "העלייה המשוערת בסיכוי הרכישה של גולש חדש מתלבט שמוצע לו צ'אט.",
    "Cost per chat": "עלות לצ'אט",
    "Agent time or tooling, per chat offered.": "זמן נציג או עלות כלים, לכל צ'אט שמוצע.",
    "Coupon orders": "הזמנות מקופונים",
    "Chat orders": "הזמנות מצ'אט",
    "Discount on sure orders": "הנחה על הזמנות בטוחות",
    "Chat cost": "עלות הצ'אט",
    "Gain": "רווח",
    "Cost": "עלות",
    "Net": "נטו",
    "Net effect": "האפקט נטו",
    "Amount": "סכום",
    "<b>{x} extra orders, net {net}.</b> The coupon needs at least <b>{be} pts</b> of uplift to pay for itself: "
    "{base} of the visits that get one would buy anyway, and they take the {d}% discount too. A coupon for "
    "<i>every</i> returning visitor here would discount {all_ret} orders that happen anyway; the rule discounts "
    "{rule}. The dataset records no interventions, so the uplifts are yours to set.":
        "<b>{x} הזמנות נוספות, ובסך הכול {net} נטו.</b> כדי שהקופון ישתלם, הוא צריך שיפור של לפחות <b>{be} נק׳</b>: "
        "{base} מהביקורים שמקבלים קופון היו קונים בכל מקרה, וגם הם מקבלים את ההנחה של {d}%. קופון ל<i>כל</i> "
        "גולש חוזר כאן היה נותן הנחה על {all_ret} הזמנות שהיו קורות בכל מקרה; הכלל נותן הנחה על {rule} בלבד. "
        "בנתונים לא תועדו התערבויות, ולכן את גודל השיפור קובעים אתם.",
}
