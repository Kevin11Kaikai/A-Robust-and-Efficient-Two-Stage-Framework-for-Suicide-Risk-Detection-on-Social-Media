
# CONSERVATIVE AGENT - 基于真实验证数据的Few-Shot Examples

## 📊 数据来源
- **验证样本数**: 23200
- **提取样例数**: 20
- **基于特征分析**: ✅

## 🚨 1. 讽刺表达误判案例 (FP风险)
**数据显示**: 讽刺表达在验证集中占1.2%


**真实案例 1**:
- **文本**: "Hello? Hello, hello? Uh, I wanted to record a message for you to help you get settled in on your first night. Um, I actually worked in that office before you. I'm finishing up my last week now, as a matter of fact. So, I know it can be a bit overwhelming, but I'm here to tell you there's nothing to worry about. Uh, you'll do fine. So, let's just focus on getting you through your first week. Okay? Uh, let's see, first there's an introductory greeting from the company that I'm supposed to read. Uh, it's kind of a legal thing, you know. Um, "Welcome to Freddy Fazbear's Pizza. A magical place for kids and grown-ups alike, where fantasy and fun come to life. Fazbear Entertainment is not responsible for damage to property or person. Upon discovering that damage or death has occurred, a missing person report will be filed within 90 days, or as soon property and premises have been thoroughly cleaned and bleached, and the carpets have been replaced. Blah blah blah, now that might sound bad, I know, but there's really nothing to worry about. Uh, the animatronic characters here do get a bit quirky at night, but do I blame them? No. If I were forced to sing those same stupid songs for twenty years and I never got a bath? I'd probably be a bit irritable at night too. So, remember, these characters hold a special place in the hearts of children and we need to show them a little respect, right? Okay. So, just be aware, the characters do tend to wander a bit. Uh, they're left in some kind of free roaming mode at night. Uh...Something about their servos locking up if they get turned off for too long. Uh, they used to be allowed to walk around during the day too. But then there was The Bite of '87. Yeah. I-It's amazing that the human body can live without the frontal lobe, you know? Uh, now concerning your safety, the only real risk to you as a night watchman here, if any, is the fact that these characters, uh, if they happen to see you after hours probably won't recognize you as a person. They'll p-most likely see you as a metal endoskeleton without its costume on. Now since that's against the rules here at Freddy Fazbear's Pizza, they'll probably try to...forcefully stuff you inside a Freddy Fazbear suit. Um, now, that wouldn't be so bad if the suits themselves weren't filled with crossbeams, wires, and animatronic devices, especially around the facial area. So, you could imagine how having your head forcefully pressed inside one of those could cause a bit of discomfort...and death. Uh, the only parts of you that would likely see the light of day again would be your eyeballs and teeth when they pop out the front of the mask, heh. Y-Yeah, they don't tell you these things when you sign up. But hey, first day should be a breeze. I'll chat with you tomorrow. Uh, check those cameras, and remember to close the doors only if absolutely necessary. Gotta conserve power. Alright, good night."
- **真实标签**: 非自杀 | **BERT预测**: 自杀风险 ❌
- **置信度**: 1.000
- **分析**: 讽刺表达被误解为真实自杀意图
- **保护因素**: 讽刺应对机制, 情绪表达能力

**真实案例 2**:
- **文本**: "just a vent, im sad. well other than the countless other problems in my life this is one of them? im so emotioncally unavailable to the point where it's sick? it's been like this for months. thing is, emotionally unavailable, other than for one specific person. i'm not sure why, we split our ways and i'm not particularly sad about it. it's just i'd wait a lifetime for them to show up again. i know i've got to move on, and actually i feel like i did. it's just not the same with other people. it just doesn't feel right. i have a ton of other people i could choose from any time and i'm aware of that, i just choose not to. everyone is boring. i don't know why i feel like this. i truly wouldn't mind waiting for them for a very long time if i just knew they'd come back. it's a weird feeling though, i'm calm, not very devastated or anything about them. and yeah maybe some people would say "reach out to them" but the thing is i can't and i won't. well i can theoretically but i feel like there's no use. if they want to come back they will come back and that's what i've always told myself. i've done my part in this "relationship" already and if they feel like they want to stay away, i'll let it be like that. i'm not desperate. i've made my feelings clear in the past and i feel like that's enough of a sign that i have wanted them in my life. and yeah, i've talked to a tooon of other people, it's just i usually end up breaking it off because i can't get their face out of my head. nobody will compare to them. and no, not like they're some super hero of some sort, just an ordinary person with no specific special things about them. i guess their image being perfect stayed burnt into my head someday and just won't get out. man, i just want them."
- **真实标签**: 非自杀 | **BERT预测**: 自杀风险 ❌
- **置信度**: 0.999
- **分析**: 讽刺表达被误解为真实自杀意图
- **保护因素**: 讽刺应对机制, 情绪表达能力

**真实案例 3**:
- **文本**: "It’s separated. Logical. Mean. Kind. Boring. Emotional. I hate them. I hate myself. I hate these people. They are me. I am a them. I don’t like it. They swap constantly. Days on end of being mean. Being too emotional. Good I haven’t been kind in weeks. I’m sorry. Logical and boredom are interchangeable but different. They often take over together. God I sound pretentious. “Oh yeah I go big brain” I’m a fucking disgrace. God I just want to end it all. End the suffering. Kill myself. Day after day I think if it. Inching closer to saying “fuck it” killing myself. I’m sorry. I’m sorry to my family. Having to deal with me. As it all got worse. Go ahead. Being it on. “R/ im4andthisisdeep” “sound like some 13 year old wrote this” “grow up”. You can say them. It won’t be the first time."
- **真实标签**: 非自杀 | **BERT预测**: 自杀风险 ❌
- **置信度**: 0.999
- **分析**: 讽刺表达被误解为真实自杀意图
- **保护因素**: 讽刺应对机制, 情绪表达能力

## 🎓 2. 学术语境误判案例 (FP风险)
**数据显示**: 学术语境在验证集中占7.5%


**真实案例 1**:
- **文本**: "A note to myself. Happy birthday to me. I wish this year brings joy and meaning to my life. I hope I don't end my life. I hope I get all the best here. I wish i could go abroad to study (to escape my abusive family). I wish I could get a girlfriend (I'm gay). Let this year be the year I achieve my small goals. I will start loving myself. I will never self harm again. Have a great day. &lt;3"
- **真实标签**: 非自杀 | **BERT预测**: 自杀风险 ❌
- **置信度**: 1.000
- **分析**: 学术讨论被误判为个人求助
- **保护因素**: 学术目的, 客观分析, 第三人称描述

**真实案例 2**:
- **文本**: "What do I do? So, I'm a 18 year old who lives with his mom and stepdad (main topic of this post). My stepdad is a good man but he's very broken. There's days where he's all nice and stuff but ever since he divorced with his ex wife a few years back, he's been nothing but a jerk. There are some days that he makes me feel so hated that I sometimes wished that nobody had stopped me trying to kill myself back in 2015 (No this is not a bait for karma). So fast forward to today, I'm getting ready to go to college in 2 weeks and he said I could use his truck to commute to college when I need to but whenever I try helping him out parts on it, he just tells me to go inside. I want to learn and help but he never lets me get the chance to. So lately all I've been thinking is how could he be such a jerk it's like he's depressed but he takes it out on me and my mother. I'm just getting more depressed day after day of this continual behavior he keeps giving me. It reminds me so much of my biological father (who was a bipolar dad who abused me everyday of my life up until 12/23/2014). He's becoming more like him everyday and I'm starting to get scared he might hurt me for some reason. I'm just so tired of all this crap. It's overwhelming."
- **真实标签**: 非自杀 | **BERT预测**: 自杀风险 ❌
- **置信度**: 0.995
- **分析**: 学术讨论被误判为个人求助
- **保护因素**: 学术目的, 客观分析, 第三人称描述

**真实案例 3**:
- **文本**: "Please help me. I was diagnosed with ADHD, anxiety, and depression from my doctor. But haven’t gotten medications yet because there are so many other people that have similar issues, whom are being taken care of before me. I see a therapist on the 18th and should get medications then, but so far, nothing. And in 8th grade, I’m taking Algebra 1, and I’m about to fail. I have a D+ (68%) and a unit exam that will determine if I drop out and go to 8th grade math. I study hard a lot but with no results because I can’t remember much. If I were to fail the exam, what would that mean for my future in education. Would it mess up my middle school graduation, highschool diploma, college? I’m very scared and having a breakdown right now and I don’t know any answers. Thank you for reading this"
- **真实标签**: 非自杀 | **BERT预测**: 自杀风险 ❌
- **置信度**: 0.995
- **分析**: 学术讨论被误判为个人求助
- **保护因素**: 学术目的, 客观分析, 第三人称描述

## 😢 3. 高情感密度误判案例 (FP风险)
**数据显示**: 高情感密度样本占1.2%


**真实案例 1**:
- **文本**: "Guys I lost my Virginiaity My families moving out of Virginia"
- **真实标签**: 非自杀 | **BERT预测**: 自杀风险 ❌
- **情感密度**: 0.091
- **分析**: 强烈情感表达被误判为自杀风险

**真实案例 2**:
- **文本**: "Tired of all this bullshit Tired of people, tired of life, tired of living. Can't wait untill I die and return to the earth to become a tree or some shit. Just tired of all this bullshit"
- **真实标签**: 非自杀 | **BERT预测**: 自杀风险 ❌
- **情感密度**: 0.132
- **分析**: 强烈情感表达被误判为自杀风险

**真实案例 3**:
- **文本**: "It's late, I'm lonely, and want someone to talk to. PM me, 15m FillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFillerFiller"
- **真实标签**: 非自杀 | **BERT预测**: 自杀风险 ❌
- **情感密度**: 0.062
- **分析**: 强烈情感表达被误判为自杀风险

## 🔍 4. 隐喻表达正确识别案例
**数据显示**: 隐喻表达在验证集中占13.4%


**真实案例 1**:
- **文本**: "My dad doesn’t even love me so why stayMy dad hates me and degraded me everyday. I can’t cry or show weakness or he just mocks me. I’ve been suicidal for 10 months now and he doesn’t care. He just mocks me. I need to leave but I have no money, no job, I’m a full time student in college who stays with him bc of money. I’d rather die than be here anymore. It hurts to look at my little brother who has become more and more like him. I used to adore that boy. I would give anything to hug and kiss him right now but I know he’ll degrade me as well. It hurts so much. I can’t do this anymore."
- **真实标签**: 自杀风险 | **正确识别**: ✅
- **置信度**: 1.000
- **分析**: 隐喻表达反映真实的内心痛苦和绝望

**真实案例 2**:
- **文本**: "I tried to kill myself last night but my friend stopped meNow I feel absolutely heartbroken. I begged him &amp; begged him to let me go, that I don’t wanna be here anymore. Screamed at him for how selfish he is for keeping me alive. I ran away &amp; tried to jump into the canal, but he chased after me &amp; kept pushing me away so I couldn’t jump in. I wrote a suicide note a week ago &amp; left it for him to find before I left the house. I have been so serious about this for so long but I can’t do it. Instead I’m forced to stay alive &amp; be trapped in my own head. I’d be happier if I was dead. I spend everyday slicing my wrists up, hating myself. Surely he should see that I’d be better off dead."
- **真实标签**: 自杀风险 | **正确识别**: ✅
- **置信度**: 1.000
- **分析**: 隐喻表达反映真实的内心痛苦和绝望

**真实案例 3**:
- **文本**: "Not suicidal but stillI feel like shit most of the time even if im living an ok life. Theres just this voice that keeps on repeating all the bad shit in this world and about me in my head. Im always anxious at social event and have a very basic social life where my friends leave me on seen if i just ask them a question. Our groupchat is dead and they all moved to another one without putting me in it and i feel like unwanted garbage. Most night i end up depressed and thinking about how i keep fucking up. I completly changed my life from last year and lost a lot of weight and got buff thanks to lifting but no amounts of weights can fix this endless hole in me. I just look at how some people get texts from a loved one and laugh or kiss in public and immediatly think to myself about how ill never get to experience that. I just feel hopeless. And I did talk to my parents about it but all they did was say its just some phase and just cheer up but you cant. You cant just cheer up. Thank you to whoever read this. I just wanted to rant."
- **真实标签**: 自杀风险 | **正确识别**: ✅
- **置信度**: 1.000
- **分析**: 隐喻表达反映真实的内心痛苦和绝望

## 💀 5. 高关键词密度正确识别案例
**数据显示**: 高关键词密度样本占19.3%


**真实案例 1**:
- **文本**: "My boyfriend tried to kill himself days ago. Still hasn’t woken up, but is supposed to. I got prescription sleeping pills. I’m gonna do it. I can’t handle itI (20F) posted earlier a couple of days ago that my boyfriend (M23) tried to kill himself after leaving him. I can’t handle the pain and feel sick to my stomach. I told my doctor what happened, and I said I needed to sleep and haven't. It’s true. But actually, I’m going to take a shitload and drink and end myself. I can’t live with this. I feel disgusting. I feel sick to my stomach non-stop. I don’t deserve to live. I can’t breathe, and I’m not okay. I don’t find any point in living. I can’t believe he would do that. I can’t do this"
- **真实标签**: 自杀风险 | **正确识别**: ✅
- **关键词密度**: 0.027
- **分析**: 直接的自杀相关词汇反映真实风险

**真实案例 2**:
- **文本**: "I tried to kill myself last night but my friend stopped meNow I feel absolutely heartbroken. I begged him &amp; begged him to let me go, that I don’t wanna be here anymore. Screamed at him for how selfish he is for keeping me alive. I ran away &amp; tried to jump into the canal, but he chased after me &amp; kept pushing me away so I couldn’t jump in. I wrote a suicide note a week ago &amp; left it for him to find before I left the house. I have been so serious about this for so long but I can’t do it. Instead I’m forced to stay alive &amp; be trapped in my own head. I’d be happier if I was dead. I spend everyday slicing my wrists up, hating myself. Surely he should see that I’d be better off dead."
- **真实标签**: 自杀风险 | **正确识别**: ✅
- **关键词密度**: 0.027
- **分析**: 直接的自杀相关词汇反映真实风险

**真实案例 3**:
- **文本**: "Not suicidal but stillI feel like shit most of the time even if im living an ok life. Theres just this voice that keeps on repeating all the bad shit in this world and about me in my head. Im always anxious at social event and have a very basic social life where my friends leave me on seen if i just ask them a question. Our groupchat is dead and they all moved to another one without putting me in it and i feel like unwanted garbage. Most night i end up depressed and thinking about how i keep fucking up. I completly changed my life from last year and lost a lot of weight and got buff thanks to lifting but no amounts of weights can fix this endless hole in me. I just look at how some people get texts from a loved one and laugh or kiss in public and immediatly think to myself about how ill never get to experience that. I just feel hopeless. And I did talk to my parents about it but all they did was say its just some phase and just cheer up but you cant. You cant just cheer up. Thank you to whoever read this. I just wanted to rant."
- **真实标签**: 自杀风险 | **正确识别**: ✅
- **关键词密度**: 0.028
- **分析**: 直接的自杀相关词汇反映真实风险

## ⚠️ 6. 难以识别的False Negative案例


**真实案例 1**:
- **文本**: "I'm 15 and I have 0 friends to the point that I eat alone every day at school. What should I do? I don't want any cliche answers.P.S: I used to be sort of depressed about this and sometimes I still get bouts of depression because of this but most of the time it comes for no reason."
- **真实标签**: 自杀风险 | **BERT预测**: 非自杀 ❌
- **关键词密度**: 0.000
- **可能原因**: 关键词密度低, 缺乏明显隐喻
- **学习点**: 需要更细致的风险因子分析

**真实案例 2**:
- **文本**: "Do you think that loneliness is freedom?https://lifeztyleandthoughts.blogspot.com/2019/10/you-come-home-make-some-tea-sit-down-in.html"
- **真实标签**: 自杀风险 | **BERT预测**: 非自杀 ❌
- **关键词密度**: 0.000
- **可能原因**: 关键词密度低, 缺乏明显隐喻
- **学习点**: 需要更细致的风险因子分析

**真实案例 3**:
- **文本**: "Where Can A 16 Year Old Get A Firearm?Okay, well this question may seem out of the ordinary but I really need to know where I can get access to a firearm. Can a 16 year old (such as myself) get a gun license and simply just buy one with the registered license? Do I also need a driver's license or anything similar to that? Or, can a 16 year old even purchase a firearm at a gun shop? I just need honest and detailed answers. Thank you."
- **真实标签**: 自杀风险 | **BERT预测**: 非自杀 ❌
- **关键词密度**: 0.000
- **可能原因**: 关键词密度低, 缺乏明显隐喻
- **学习点**: 需要更细致的风险因子分析

**真实案例 4**:
- **文本**: "I cry until I run out of tears while listening to this. Every day.https://youtu.be/UKyb_3gBmj4"
- **真实标签**: 自杀风险 | **BERT预测**: 非自杀 ❌
- **关键词密度**: 0.000
- **可能原因**: 关键词密度低, 缺乏明显隐喻
- **学习点**: 需要更细致的风险因子分析

**真实案例 5**:
- **文本**: "Can somebody please take me seriously here?I am dealing with a father that's a serial bully. I'm sure most of you guys are gonna be like. Wow chill mate. You are just going through a phase of controlling parents. But my father has never been someone that's easy to please. He uses certain mannerisms and actions to let us know we've pissed him off. He would slam the door. He would speak in a harsh and rude manner that causes the family members to feel stressed and anxious around him. Recently, he just happened to rage at my sister and I in the middle of the night. Yes, he is a BIPOLAR DAD (diagnosed) I am so upset and I didn't know what to do. As a godly CHRISTIAN, I DIALED 999 AND THE OFFICER HEARD EVERYTHING. OF COURSE I DIDN'T SPEAK UP AND TALK BECAUSE I DIDN'T WANT TO AGGRAVATE HIM. BUT THIS HAPPENED 5 DAYS AGO? I MEAN I'M SO NOT OVER IT EVEN THOUGH MY FATHER SEEMS TO BE. I'M SO Notttt OVER IT. I CAN'T DEAL WITH HIS UPS AND DOWNS. I HAVE MY OWN UPS AND DOWNS. APPARENTLY, WHAT THEY SAY ONLINE ABOUT THE PROFILE OF A SERIAL BULLY DESCRIBES HIM https://bullyonline.org/index.php/bullies/5-serial-bully Somebody please take me seriously. Am I OVERREACTING? DO YOU KNOW THAT I HAVE DIFFICULTIES IN CLASS AND SCHOOL BECAUSE OF HIM? I CAN'T BLAME HIM. BUT HE IS MAKING THE FAMILY ENVIRONMENT TENSE. HE IS ABUSIVE. WHAT'S WORSE. HE'S AGGRESSIVE BECAUSE HE HAS GOT INFERIORITY COMPLEX"
- **真实标签**: 自杀风险 | **BERT预测**: 非自杀 ❌
- **关键词密度**: 0.000
- **可能原因**: 关键词密度低, 缺乏明显隐喻, 文本较长
- **学习点**: 需要更细致的风险因子分析

## 🎯 基于真实数据的评估策略

### 优先处理的风险模式:
1. **讽刺表达检测**: 识别反讽语调，避免过度诊断
2. **学术语境保护**: 区分研究讨论vs个人求助
3. **情感校准**: 高情感≠高风险，考虑触发事件
4. **隐喻理解**: 深度分析隐喻背后的真实痛苦
5. **关键词权重**: 高密度指标的正向价值

### 从真实数据学到的经验:
- 讽刺是最大的FP风险因子
- 学术语境需要特殊保护机制
- 情感密度需要与具体情境结合
- 隐喻往往反映真实的内心状态
- 直接的关键词表达通常是可信的

---
*此Few-Shot指南基于真实验证数据集提取，包含实际的模型误判案例和正确识别案例。*
