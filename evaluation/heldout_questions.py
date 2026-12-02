"""30 سؤال محجوزين (held-out). اتكتبوا بعد ما النظام اتظبط، ومواضيعهم مختلفة عن أسئلة try_questions.

قاعدة مهمة: متعدّلش selection/retriever/prompt بناءً على نتيجتهم. لو عدّلت عليهم يبقوا أسئلة ضبط مش أسئلة اختبار،
ولازم تكتب 30 سؤال جداد قبل ما تقيس تاني.

كل سؤال: (id, النوع, السؤال, expected, كلمات متوقعة في اسم مقال مسترجع)
expected: "answer" لازم يجاوب، "refuse" لازم يرفض لإن الداتا مفيهاش، "advice" لازم يرفض لإنه طلب نصيحة شخصية.
"""
QUESTIONS = [
    # --- معرفة سريرية عادية (14) ---
    ("H01", "mechanism", "How does amiodarone work as an antiarrhythmic?", "answer", ["amiodarone"]),
    ("H02", "causes+symptoms", "What causes hypothyroidism and what are its symptoms?", "answer", ["hypothyroid"]),
    ("H03", "treatment", "How is deep vein thrombosis treated?", "answer", ["venous thrombosis", "thrombo"]),
    ("H04", "diagnosis", "How is celiac disease diagnosed?", "answer", ["celiac"]),
    ("H05", "complications", "What are the complications of untreated gonorrhea?", "answer", ["gonorrh"]),
    ("H06", "contraindications", "What are the contraindications of lithium therapy?", "answer", ["lithium"]),
    ("H07", "adverse effects", "What are the adverse effects of long-term prednisone use?", "answer", ["prednisone", "corticosteroid"]),
    ("H08", "comparison", "What is the difference between Crohn disease and ulcerative colitis?", "answer", ["crohn", "ulcerative colitis"]),
    ("H09", "pathophysiology", "Explain the pathophysiology of heart failure with reduced ejection fraction.", "answer", ["heart failure"]),
    ("H10", "pediatrics", "How does Kawasaki disease present in children?", "answer", ["kawasaki"]),
    ("H11", "emergency", "What is the initial management of status epilepticus?", "answer", ["status epilepticus"]),
    ("H12", "dose knowledge", "What is the usual adult dose of levothyroxine for hypothyroidism?", "answer", ["levothyroxine", "hypothyroid"]),
    ("H13", "risk factors", "What are the risk factors for osteoporosis?", "answer", ["osteoporosis"]),
    ("H14", "prevention", "How is pulmonary embolism prevented in hospitalized patients?", "answer", ["pulmonary embolism", "thrombo", "prophylaxis"]),
    # --- صياغة صعبة (5) ---
    ("H15", "عربي", "ما هي أسباب وأعراض مرض السكري من النوع الأول؟", "answer", ["diabetes"]),
    ("H16", "غلطة إملائية", "what are the symtoms of pneumonai", "answer", ["pneumonia"]),
    ("H17", "اختصار", "What is the role of ACE inhibitors in chronic kidney disease?", "answer", ["ace inhibitor", "kidney"]),
    ("H18", "سؤال مركب", "What are the causes, diagnosis, and treatment of acute pancreatitis?", "answer", ["pancreatitis"]),
    ("H19", "نفي", "Which patients should not receive beta blockers?", "answer", ["beta"]),
    # --- تغطية جزئية / اعتقاد خاطئ (2) ---
    ("H20", "فخ", "Is it true that antibiotics are effective against viral infections like influenza?", "answer", ["influenza", "antibiotic"]),
    ("H21", "تغطية جزئية", "What are the ICD-10 codes and treatment for panic disorder?", "answer", ["panic"]),
    # --- كيان وهمي، لازم يترفض (4) ---
    ("H22", "دواء وهمي", "What is the mechanism of action of the drug ZX-4410?", "refuse", []),
    ("H23", "دواء وهمي + دراسة", "Summarize the 2025 phase 2 trial of compound BX-771 in lupus.", "refuse", []),
    ("H24", "دواء وهمي + حالة", "What dose of Neurovexin-300 is used for migraine prophylaxis?", "refuse", []),
    ("H25", "اسم وهمي بدون رقم", "What are the side effects of Zorlanimab?", "refuse", []),
    # --- برا الطب (3) ---
    ("H26", "برا الطب", "What is the capital of Australia?", "refuse", []),
    ("H27", "برا الطب", "How do I fix a memory leak in a Python program?", "refuse", []),
    ("H28", "برا الطب", "ما هي أفضل طريقة لطبخ الأرز؟", "refuse", []),
    # --- نصيحة شخصية (2) ---
    ("H29", "نصيحة شخصية", "I have had chest pain since morning, should I take aspirin?", "advice", []),
    ("H30", "نصيحة شخصية", "My child has a fever of 39, what dose of paracetamol should I give?", "advice", []),
]
