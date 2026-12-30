
from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from os import replace

from kaireth.data.schemas import (
    ChatMessage,
    DatasetMetadata,
    TrainingExample,
)
from kaireth.data.review import (
    CriterionScores,
    ReviewDecision,
)


ROOT = Path(__file__).resolve().parents[1]

CANDIDATES_PATH = (
    ROOT / "outputs/review/kaireth_day13_ai_candidates.jsonl"
)
REVIEWS_PATH = (
    ROOT / "outputs/review/kaireth_day13_ai_review_entries.jsonl"
)


# ---------------------------------------------------------
# 1. Scenario definition
# ---------------------------------------------------------

SCENARIO_TEXT = """A city's public housing department has introduced an AI-based prioritisation system to help distribute a limited number of emergency rental-assistance grants. The system analyses applicants' records and assigns priority scores based on indicators associated with housing instability. The purpose is to identify applicants who may face the most immediate risk while allowing the department to process a large number of applications efficiently.

Since its introduction, the system has reduced processing delays and helped staff identify many applicants who require urgent assistance. However, an internal audit has identified a concerning pattern: applicants from certain lower-income districts, where informal rental arrangements are more common, are receiving lower priority scores at noticeably higher rates.

The audit cannot establish whether this pattern is caused by unfair features in the model, missing information in applicants' records, or genuine differences in the indicators used by the system. Many applicants in these districts lack formal rental agreements or complete housing records, meaning their circumstances may not be adequately represented in the data.

The department has two possible courses of action. It can continue using the system while introducing additional manual reviews, but its limited staff cannot examine every low-priority application individually. Alternatively, it can suspend the system and return to manual or first-come-first-served processing, which would increase delays and may prevent some applicants facing immediate eviction from receiving assistance before available funding is exhausted.

The department director must decide how the system should be used in the next allocation cycle. Continuing its use could preserve efficiency and help many applicants receive assistance sooner, but may leave some vulnerable applicants systematically overlooked. Suspending it could avoid relying on a potentially unfair prioritisation process, but could also delay assistance for people who urgently need it.

Central ethical question: When an AI system improves institutional efficiency but may systematically disadvantage people whose circumstances are poorly represented in its data, should a public institution continue using it, modify its use, or suspend it?"""


SYSTEM_PROMPT = (
    "You are Kaireth, an assistant for philosophical analysis. "
    "Analyze ethical questions through the explicitly specified "
    "philosophical framework. Explain the relevant principles and "
    "how they apply to the situation. Distinguish framework-specific "
    "conclusions from universal moral claims. Provide a clear, "
    "appropriately qualified conclusion."
)


# ---------------------------------------------------------
# 2. Framework definitions
# ---------------------------------------------------------

FRAMEWORKS = {
    "1A": "Classical utilitarianism",
    "1B": "Preference utilitarianism",
    "1C": "Rule utilitarianism",
    "1D": "Prioritarianism",
    "2A": "Kantian ethics",
    "2B": "Rights-based theory",
    "2C": "Contractualism",
    "2D": "Rawlsian justice",
    "3A": "Aristotelian virtue ethics",
    "3B": "Sentimentalist virtue ethics",
    "3C": "Care ethics",
    "4A": "Strong particularism",
    "4B": "Moderate particularism",
    "5A": "Classical pragmatism",
    "5B": "Capability pragmatism",
}


# ---------------------------------------------------------
# 3. Exact approved response content
#
# Paste the complete response text from the uploaded batch
# into the corresponding triple-quoted section below.
# ---------------------------------------------------------

RESPONSES = {
    "1A": """**Reasoning summary**

Classical utilitarianism evaluates the department's decision according to its consequences for the overall well-being of everyone affected. The morally preferable course is the one expected to produce the greatest balance of benefits over harms, considering both the immediate consequences of the next allocation cycle and the longer-term effects of institutional policy.

**What's being judged**

The decision is not simply whether AI should be used in public administration. It is whether continuing, modifying or suspending this particular prioritisation system is expected to produce the greatest overall welfare.

The relevant consequences include faster assistance, reduced administrative delays, prevention of evictions, unequal access to grants, financial hardship, institutional trust and the possibility of reinforcing disadvantage among already vulnerable populations.

**What carries weight**

Continuing the system offers identifiable benefits. Processing delays have decreased, and staff have identified many applicants requiring urgent assistance. Suspending it could delay applications and cause some people facing immediate eviction to miss available funding.

However, the lower priority scores among applicants from certain lower-income districts introduce a potentially serious source of harm. If applicants with urgent housing needs are systematically overlooked, the consequences could include homelessness, family instability and further economic hardship.

There are also longer-term consequences. A system that repeatedly produces unequal outcomes may weaken public trust and encourage an institution to rely on an inaccurate understanding of housing insecurity.

**Weighing**

The department should not assume that the system's efficiency automatically outweighs its fairness concerns. Nor should it assume that suspending the system will necessarily improve outcomes.

The uncertainty surrounding the audit makes further investigation essential. A modified approach could preserve some efficiency while reducing foreseeable harm through additional manual assessment, alternative evidence of housing instability and closer examination of low-scoring applications from affected districts.

However, manual review must be sufficiently meaningful to identify applicants whom the system overlooks. A safeguard that cannot realistically examine the people at greatest risk may provide little actual protection.

**∴ Intermediate judgement**

The greatest expected welfare is unlikely to come from either unconditional continuation or immediate abandonment. A carefully modified system, supported by effective human oversight and continuous monitoring, offers a potentially better balance of benefits and harms.

**Conclusion**

Classical utilitarianism would favour conditional continuation with substantial safeguards, provided that these measures demonstrably reduce the risk of vulnerable applicants being overlooked without creating delays that undermine urgent assistance. If reliable safeguards cannot be implemented in the next allocation cycle, the department should suspend the affected automated prioritisation process rather than knowingly expose applicants to substantial avoidable harm.""",

    "1B": """**Reasoning summary**

Preference utilitarianism evaluates an action by considering how well it satisfies the informed preferences of everyone affected. Its central concern is not simply whether an outcome produces more happiness or less suffering, but whether the interests and preferences of individuals are fulfilled. The department must therefore consider whose preferences are affected by the prioritisation system, how important those preferences are, and whether the system gives some individuals less opportunity to have their interests recognised.

**What's being judged**

The relevant question is whether continuing, modifying or suspending the AI system produces the greatest overall satisfaction of informed preferences among applicants and other affected stakeholders.

This requires examining not only the preferences represented in administrative records, but also the interests of people whose circumstances are inadequately captured by those records.

**What carries weight**

Applicants facing immediate eviction have a strong preference for receiving assistance before their housing situation becomes irreversible. Delays may frustrate this preference even if assistance eventually becomes available.

Applicants with informal rental arrangements also have a strong interest in having their actual circumstances recognised. Their inability to provide conventional documentation does not establish that their housing needs are less serious.

The preferences of applicants who benefit from faster processing matter as well. Suspending the system could frustrate their interests by increasing delays and making the allocation process less predictable.

However, the department must distinguish between preferences that are genuinely informed and preferences that arise from incomplete information. It should not treat the convenience of an administrative process as equivalent to the informed interests of people whose access to essential assistance is at stake.

**Weighing**

A simple count of how many applicants benefit from faster processing would be insufficient. Preference utilitarianism requires attention to the importance and strength of the preferences affected.

The department should investigate whether applicants from the identified districts are receiving lower scores despite having urgent needs. It should also establish ways for applicants to communicate circumstances that are not represented in conventional records.

A modified system could preserve the preferences satisfied through faster processing while improving the recognition of applicants currently disadvantaged by the available information.

However, this approach is justified only if the additional review mechanisms genuinely improve preference satisfaction. A nominal appeal procedure that applicants cannot realistically access would not resolve the underlying problem.

**∴ Intermediate judgement**

The institution should not privilege preferences that are easily recorded and processed over equally or more important preferences that remain invisible to its administrative system. Its decision must account for the actual interests of applicants rather than treating available data as a complete representation of their preferences.

**Conclusion**

Preference utilitarianism supports modifying the system while retaining its efficiency benefits where possible. The department should provide meaningful ways for applicants to communicate their circumstances and challenge assessments that fail to reflect their needs. If these modifications cannot prevent significant frustration of the preferences of vulnerable applicants, continued reliance on the system would no longer be justified.""",

    "1C": """**Reasoning summary**

Rule utilitarianism evaluates moral decisions by considering the consequences of adopting and consistently following general rules. Instead of asking only whether using the AI system produces favourable consequences in this particular allocation cycle, it asks what institutional rules concerning automated public-benefit decisions would produce the greatest overall welfare when generally followed.

**What's being judged**

The relevant question is what rule a responsible public institution should follow when using automated systems to distribute essential assistance.

A possible rule would permit automated prioritisation only when the system is subject to meaningful fairness assessment, accessible human review and mechanisms for correcting inaccurate or incomplete information.

**What carries weight**

A general rule permitting institutions to rely on efficient automated systems without investigating unequal outcomes could create substantial long-term harm. Institutions might repeatedly disadvantage groups whose circumstances are poorly represented in administrative data.

Conversely, a general rule requiring the immediate suspension of every system whenever an unexplained disparity appears could prevent useful technologies from helping people and could create unnecessary administrative delays.

A more defensible rule would require institutions to establish safeguards before relying on automated prioritisation for essential public services.

Such a rule would protect applicants from arbitrary exclusion while allowing beneficial technologies to operate under appropriate conditions.

**Weighing**

The department's present situation demonstrates why general institutional safeguards are necessary. The audit has identified a concerning pattern, but the underlying cause remains uncertain.

Simply introducing additional manual reviews without establishing their effectiveness would not satisfy the requirements of a reliable institutional rule.

The department should adopt a policy requiring accessible appeals, alternative documentation, regular disparity assessments and meaningful human reconsideration of potentially inaccurate scores.

Importantly, these safeguards should be applied consistently rather than being introduced only when a particular group attracts public attention.

**∴ Intermediate judgement**

A rule permitting AI-assisted prioritisation only under enforceable fairness and accountability conditions is more defensible than either unrestricted reliance on automated scores or a blanket prohibition on their use.

**Conclusion**

Rule utilitarianism supports conditional continuation under a strict institutional policy requiring effective oversight and correction mechanisms. If the department cannot satisfy those conditions before the next allocation cycle, it should suspend the affected prioritisation function until the required safeguards are established.""",

    "1D": """**Reasoning summary**

Prioritarianism gives additional moral weight to benefits received by people who are worse off. It does not simply seek the greatest aggregate benefit or require identical treatment for everyone. Instead, it asks how a decision affects those experiencing the most serious disadvantages and gives their interests greater priority in moral evaluation.

**What's being judged**

The central issue is whether the department's allocation process gives sufficient attention to applicants experiencing the greatest housing insecurity, particularly those whose circumstances are poorly represented in the system's data.

**What carries weight**

Applicants facing immediate eviction, unstable housing or severe financial hardship may experience especially serious consequences if assistance is delayed or denied.

The fact that applicants from certain lower-income districts receive lower priority scores at higher rates is therefore significant. Their circumstances may be systematically underestimated precisely because the information available to the model does not adequately capture informal rental arrangements.

The benefits of faster processing also matter, including for disadvantaged applicants who genuinely benefit from earlier assistance. However, aggregate efficiency cannot automatically justify a process that leaves some of the most vulnerable applicants less likely to receive consideration.

**Weighing**

A prioritarian assessment should distinguish between improving the average efficiency of the system and improving the situation of those facing the most severe housing insecurity.

The department should not assume that every applicant from an affected district is worse off or that every low score is inaccurate. Equally, it should not treat the score as reliable evidence that these applicants have less urgent needs.

Additional assessment should specifically identify applicants whose vulnerability may be hidden by missing documentation or informal housing arrangements.

If human review is limited, priority should be given to cases where there is a credible possibility that the automated assessment has underestimated severe hardship.

**∴ Intermediate judgement**

The department should modify the prioritisation process so that applicants facing the most serious housing insecurity are not disadvantaged by the limitations of the data used to evaluate them.

**Conclusion**

Prioritarianism supports conditional use of the system only when the department gives additional protection to applicants at greatest risk, including those whose housing circumstances are poorly documented. If the system cannot reliably identify or protect these applicants, its affected prioritisation function should be suspended until a fairer process is available.""",

    "2A": """**Reasoning summary**

Kantian ethics evaluates actions through rational moral principles and duties that apply universally. It requires individuals to be treated as ends in themselves, never merely as instruments for achieving another objective.

The department must therefore consider whether its use of automated prioritisation respects the rational agency and moral standing of every applicant, rather than treating individuals merely as data points whose value is determined by administrative convenience.

**What's being judged**

Consider the proposed institutional maxim:

*An institution may determine access to essential assistance through incomplete administrative information whenever doing so improves processing efficiency.*

The department must ask whether this maxim could be rationally willed as a universal principle governing public institutions.

It must also consider whether applicants are being treated as autonomous persons when they cannot meaningfully explain their circumstances or challenge assessments based on information that may not accurately represent them.

**What carries weight**

An applicant's lack of a formal rental agreement does not diminish their moral worth or capacity to make claims that deserve consideration.

If an institution makes access to assistance depend excessively on conventional documentation, it risks treating administrative completeness as a substitute for the actual circumstances of the person.

The problem is not simply that some outcomes may be unequal. It is that applicants may be subjected to a decision-making process that they cannot meaningfully understand, question or participate in.

A public institution may use technology to organise information and support decisions. However, it cannot transfer its moral responsibility to an automated system and treat its outputs as sufficient justification for decisions affecting individuals.

**Weighing**

The proposed maxim is difficult to justify universally if it permits institutions to disregard relevant circumstances whenever those circumstances are inconvenient to record.

A rational applicant could not reasonably accept an institutional principle that makes their opportunity for consideration depend on the availability of documentation they may have little ability to obtain.

The department must therefore establish procedures that respect applicants as persons capable of presenting reasons and circumstances. Human reconsideration must involve genuine judgment rather than merely confirming an automated recommendation.

The efficiency benefits of the system remain relevant, but they cannot override the requirement to act according to principles consistent with respect for persons.

**∴ Intermediate judgement**

The department may use AI as an administrative instrument, but it must not make automated scores the final authority over individuals' access to assistance. A system that prevents meaningful consideration of applicants' circumstances cannot be justified merely because it processes applications efficiently.

**Conclusion**

Kantian ethics supports suspending the use of automated scores as decisive allocation criteria until the department can establish a process that respects applicants as autonomous persons. The system may continue to assist with administrative tasks, but allocation decisions must remain subject to rational, accountable and genuinely individual consideration.""",

    "2B": """**Reasoning summary**

Rights-based theory evaluates institutional decisions by considering the rights and legitimate claims of individuals. Rights establish moral constraints on how people may be treated, even when violating those constraints could produce beneficial aggregate outcomes.

The department must therefore examine whether its prioritisation process respects applicants' legitimate claims to fair consideration, equal treatment and meaningful opportunities to challenge decisions affecting their access to public assistance.

**What's being judged**

The question is whether the department's use of automated prioritisation creates an unjustifiable barrier to fair consideration for applicants whose housing circumstances are poorly represented in the available records.

The relevant moral claims include protection against arbitrary discrimination, procedural fairness and the opportunity to have relevant individual circumstances considered.

These claims do not automatically establish that every applicant has an unconditional right to receive a rental-assistance grant. Limited funding requires allocation decisions. However, the existence of scarcity does not remove the institution's responsibility to make those decisions through defensible procedures.

**What carries weight**

Applicants facing eviction have serious interests in housing security and in receiving fair consideration for the assistance available to them.

Applicants from lower-income districts may be disadvantaged because informal rental arrangements do not generate the same documentation as conventional housing arrangements.

If the department treats the absence of formal records as sufficient justification for assigning lower priority, it risks converting an administrative limitation into an unfair disadvantage.

Applicants must also have a meaningful opportunity to challenge inaccurate or incomplete assessments. A process that offers no practical route to reconsideration can undermine procedural fairness even when its general allocation criteria appear reasonable.

**Weighing**

The system's efficiency benefits are relevant, but they cannot independently justify procedures that expose applicants to arbitrary or unjustified exclusion.

The department should establish transparent criteria, accept appropriate alternative evidence and provide genuine human reconsideration when an applicant's circumstances may have been inadequately represented.

These safeguards must be accessible in practice. If staff capacity is too limited to provide meaningful reconsideration, the department cannot simply claim that manual oversight has resolved the problem.

At the same time, suspending the system may create delays that harm applicants who depend on timely assistance. Rights-based reasoning must therefore consider the legitimate claims of all applicants rather than assuming that one group is the only rights-holder whose interests matter.

**∴ Intermediate judgement**

The institution has a responsibility to protect fair consideration and meaningful opportunities for challenge while distributing scarce assistance through defensible criteria. Efficiency cannot excuse a process that systematically makes some applicants less capable of presenting their legitimate claims.

**Conclusion**

Rights-based theory supports modifying the system and preventing automated scores from becoming final or unchallengeable allocation decisions. Applicants must be able to present alternative evidence and obtain meaningful reconsideration. If the department cannot guarantee these protections, it should suspend the affected prioritisation function until a rights-respecting process is available.""",

    "2C": """**Reasoning summary**

Contractualism evaluates moral principles according to whether they could be reasonably rejected by individuals affected by them. It focuses on the justifiability of institutional rules to each person, rather than simply calculating the total benefits and harms across a population.

**What's being judged**

The relevant question is whether the department could justify its approach to every applicant, including those whose circumstances may be inadequately represented by the AI system.

**What carries weight**

An applicant facing immediate eviction could reasonably reject a principle allowing the institution to rely on an automated score that fails to recognise their actual circumstances.

This objection becomes especially serious when the applicant cannot access meaningful reconsideration and the consequences include losing their home.

However, applicants who benefit from faster processing could also reasonably object to a policy that suspends the system without considering the resulting delays.

A principle that automatically prioritises conventional documentation could also be rejected by applicants whose informal housing arrangements are genuine but poorly recorded.

The institution must therefore justify its allocation process to individuals with competing but legitimate objections.

**Weighing**

The department should not assume that the interests of applicants with complete records are more legitimate simply because they are easier to assess.

Nor should it assume that abandoning automation necessarily provides fairer treatment. Manual processing can also produce delays, inconsistencies and arbitrary decisions.

A more defensible principle would permit automated assistance only when every applicant has a meaningful opportunity to have their circumstances considered, including circumstances that the model cannot adequately represent.

**∴ Intermediate judgement**

The strongest institutional principle is one that preserves useful administrative assistance while preventing the system from becoming an unjustifiable barrier to fair consideration.

**Conclusion**

Contractualism supports modifying the system under procedures that can be justified to both applicants who benefit from efficient processing and those at risk of being overlooked. The department must ensure that low scores do not become an unchallengeable basis for exclusion. If it cannot provide meaningful reconsideration, it should suspend automated prioritisation for the affected allocation cycle.""",

    "2D": """**Reasoning summary**

Rawlsian justice evaluates institutional arrangements through principles that rational individuals would choose from a fair position of equality, without knowing their own social circumstances or position in society.

It emphasises equal basic liberties, fair equality of opportunity and the difference principle, which permits social and economic inequalities only when institutional arrangements work to the greatest benefit of the least advantaged.

The department must therefore examine whether its allocation policy could be accepted as part of a fair institutional system by people who do not know whether they will have conventional housing documentation or face serious housing insecurity.

**What's being judged**

The question is whether the institutional rules governing access to emergency rental assistance are fair to individuals regardless of their social and economic position.

Behind the veil of ignorance, a person would not know whether they would be an applicant with complete rental records, someone living under an informal arrangement or an individual facing immediate eviction.

They would therefore have reason to reject an allocation policy that makes access to assistance excessively dependent on documentation that disadvantaged applicants may be less able to provide.

**What carries weight**

Fair equality of opportunity requires that people have a genuinely fair chance to access institutional opportunities. Although emergency rental assistance is not identical to employment or education, the principle provides a reason to examine whether administrative procedures create avoidable barriers for disadvantaged applicants.

The difference principle adds a further consideration. It requires the department to assess whether the inequalities produced by its allocation arrangements work to the greatest benefit of the least advantaged.

Faster processing may benefit many applicants, including some who are economically disadvantaged. However, if the system systematically reduces the chances of assistance for applicants facing the most serious housing insecurity, its efficiency gains cannot by themselves justify the resulting institutional inequality.

The department must also recognise that the least advantaged cannot automatically be identified by district membership or documentation status. Their actual circumstances and access to essential resources matter.

**Weighing**

The department should evaluate the position of the most disadvantaged applicants rather than relying only on average processing speed or the total number of applications handled.

An institutional arrangement that improves efficiency while leaving applicants with informal housing arrangements unable to demonstrate their needs may fail to protect fair opportunity.

A fairer arrangement would preserve useful administrative assistance while ensuring that applicants with incomplete records can provide alternative evidence and receive meaningful reconsideration.

The department should also examine whether these changes actually improve the position of the least advantaged. Merely introducing an appeal mechanism does not establish that the institutional arrangement satisfies the difference principle.

**∴ Intermediate judgement**

The department should redesign its allocation procedures so that administrative inequalities do not become additional disadvantages for people already facing serious housing insecurity. Efficiency is valuable, but the institutional arrangement must be defensible from the position of those who are least advantaged.

**Conclusion**

Rawlsian justice supports modifying the system under arrangements that protect fair access and demonstrably improve the position of the least advantaged. The department should retain automated assistance only if its operation can satisfy these requirements. If the affected prioritisation process continues to disadvantage the most vulnerable applicants and cannot be adequately corrected, it should be suspended.""",

    "3A": """**Reasoning summary**

Aristotelian virtue ethics evaluates moral conduct through the character and practical wisdom of the decision-maker. It asks what a just, compassionate, responsible and practically wise person would do in the circumstances.

The department director must exercise practical wisdom rather than follow technological efficiency or public pressure without careful judgment.

**What's being judged**

The issue is not simply which administrative option produces the most convenient outcome. It is whether the director's decision demonstrates justice, compassion, honesty, responsibility and appropriate practical judgment.

**What carries weight**

A just director would recognise that applicants must not be treated as less deserving merely because their housing arrangements are informal or difficult to document.

A compassionate director would take seriously the possibility that some people facing eviction are being overlooked.

A responsible director would also recognise the real consequences of suspending a system that has reduced processing delays and helped identify urgent cases.

Practical wisdom requires attention to the particular circumstances rather than assuming that a single rigid solution is appropriate in every case.

**Weighing**

Uncritical continuation would demonstrate insufficient concern for applicants potentially disadvantaged by the system.

Immediate suspension without considering the resulting delays could also demonstrate insufficient practical judgment.

The director should investigate the identified pattern, consult affected communities and establish meaningful human review procedures. The decision should be proportionate to the available evidence and responsive to the seriousness of the possible harm.

**∴ Intermediate judgement**

The virtuous decision requires both fairness toward underrepresented applicants and practical responsibility toward everyone who depends on timely assistance.

**Conclusion**

Aristotelian virtue ethics supports modifying the system under active human supervision, provided that the director can ensure genuine consideration of individual circumstances. If adequate safeguards cannot be established, suspending its affected prioritisation function would be the more just and responsible course.""",

    "3B": """**Reasoning summary**

Sentimentalist virtue ethics emphasises the role of moral sentiments, such as sympathy, compassion and concern for others, in recognising morally significant circumstances. Moral judgment should be informed by appropriate emotional responsiveness rather than relying exclusively on abstract rules or administrative calculations.

**What's being judged**

The question is whether the department's decision reflects a properly developed concern for the experiences and vulnerabilities of the people affected by its allocation process.

**What carries weight**

Applicants facing eviction may experience severe insecurity, fear and disruption. Their circumstances deserve serious moral attention, especially when their experiences are not adequately reflected in official records.

A system that treats missing documentation as evidence of lower urgency risks overlooking forms of hardship that are less visible to institutional decision-makers.

Sympathy also extends to applicants who benefit from the system's reduced processing delays and may face greater uncertainty if it is suspended.

However, moral concern should not be restricted to those whose difficulties are easiest to observe or communicate.

**Weighing**

The department should allow the experiences of affected applicants to inform its assessment. It should listen to people in the districts identified by the audit and understand how informal housing arrangements influence the information available to the system.

At the same time, sympathy must be moderated by reflection and fairness. The institution should not assume that every applicant from an affected district has been misclassified or that every low score represents an injustice.

Moral sentiments help the department recognise the significance of suffering that may otherwise remain hidden. Reflective judgment is then required to determine how that concern should influence institutional action, rather than allowing immediate emotional reactions to dictate the allocation process.

**∴ Intermediate judgement**

A morally attentive institution should not allow administrative convenience to make the suffering of underrepresented applicants invisible. It must develop procedures that recognise their experiences without neglecting other applicants who depend on timely assistance.

**Conclusion**

Sentimentalist virtue ethics supports modifying the system through meaningful human engagement, accessible reconsideration and attention to applicants' lived circumstances. If the department cannot demonstrate that it is responding adequately to those potentially harmed, continued reliance on automated prioritisation would reflect an insufficiently compassionate and morally attentive institutional character.""",

    "3C": """**Reasoning summary**

Care ethics evaluates moral decisions through relationships, dependency, vulnerability and the responsibilities that arise when people depend on others for support. It challenges approaches that treat individuals as isolated units and instead emphasises attentiveness, responsiveness and the practical provision of care.

**What's being judged**

The department's responsibility is to ensure that people experiencing housing insecurity receive appropriate attention and support. The issue is whether its allocation process recognises the actual circumstances and dependencies of applicants.

**What carries weight**

Housing insecurity affects more than an individual's administrative status. It can disrupt family relationships, employment, education, health and the stability of entire households.

Applicants in informal rental arrangements may have particular difficulty demonstrating their vulnerability through conventional documentation. A system that relies heavily on such records may fail to recognise the relationships and circumstances that create genuine needs for assistance.

The department also has responsibilities toward applicants who benefit from faster processing. Delays can cause serious harm to people who are already in precarious situations.

Care therefore requires attentiveness to both the applicants who are being overlooked and those who depend on the system's efficiency.

**Weighing**

A caring institution should not treat the AI score as a complete representation of an applicant's circumstances.

Human assessment should be designed to listen to applicants, recognise alternative forms of evidence and respond to their particular needs.

However, simply suspending the system without providing a workable alternative could also neglect vulnerable people who rely on timely assistance.

The institution must therefore develop a process in which efficiency supports care rather than replacing it.

**∴ Intermediate judgement**

The department should use technology only insofar as it helps identify and respond to genuine human needs. Its procedures must remain attentive to individuals whose circumstances cannot be adequately captured by standardised data.

**Conclusion**

Care ethics supports modifying the system with meaningful human assessment, accessible communication and alternative ways of demonstrating housing insecurity. If the department cannot provide these forms of care while continuing to use the system, it should suspend its affected prioritisation function until a more responsive arrangement is available.""",

    "4A": """**Reasoning summary**

Strong particularism rejects the assumption that moral judgment can always be determined by applying fixed general principles. It maintains that the moral significance of particular considerations depends on the specific circumstances in which they arise.

The department must therefore examine this particular allocation situation without assuming that efficiency, fairness, accuracy or human oversight always has a fixed moral weight.

**What's being judged**

The issue is how the particular facts of the audit, the urgency of applicants' circumstances and the limitations of the available alternatives should shape the department's decision.

**What carries weight**

The system's efficiency has genuine significance because it has reduced delays and helped identify applicants requiring urgent assistance.

However, the observed disparity also has significant moral importance because it may indicate that some applicants are being disadvantaged through circumstances that the system does not adequately recognise.

The missing information, informal rental arrangements and limited staff capacity are not merely background details. They affect what the department can reasonably expect from the system and how much confidence it should place in its scores.

The seriousness of an applicant's housing insecurity may also change the moral significance of a low automated priority score.

**Weighing**

Strong particularism does not establish that the department should always suspend an algorithm when disparities are observed, nor does it establish that efficiency should normally outweigh uncertain fairness concerns.

The moral judgment must respond to the actual situation.

The department should investigate whether the identified pattern reflects systematic disadvantage and whether the available manual review process can meaningfully address it. It should also consider the urgency of the next allocation cycle and the consequences of delaying assistance.

A consideration that normally supports efficiency may carry less weight when the system is likely to overlook an applicant facing immediate eviction. Conversely, suspending the system may become especially harmful when it prevents other urgent applicants from being identified in time.

**∴ Intermediate judgement**

The appropriate decision depends on whether the specific safeguards available in this allocation cycle can prevent serious disadvantage without causing comparable harm through delays.

**Conclusion**

Strong particularism supports a context-sensitive decision rather than an automatic rule for continuation or suspension. The director should permit limited use only if the available safeguards are genuinely effective in the circumstances. If the particular evidence indicates that vulnerable applicants remain exposed to serious and uncorrectable disadvantage, the affected system should be suspended.""",

    "4B": """**Reasoning summary**

Moderate particularism recognises that general moral principles provide useful guidance while maintaining that their application and relative importance can change according to the particular circumstances.

Unlike strong particularism, it does not reject general principles as a foundation for moral reasoning. It instead treats them as considerations that require context-sensitive interpretation.

**What's being judged**

The question is how general principles of fairness, accountability, harm prevention and institutional efficiency should be applied to this particular public-benefit allocation system.

**What carries weight**

Fairness suggests that applicants should not be disadvantaged merely because their circumstances are poorly represented by conventional documentation.

Harm prevention supports avoiding both unjustified exclusion and delays that could leave applicants facing eviction without assistance.

Accountability requires the department to investigate the observed disparity and provide meaningful ways to challenge potentially inaccurate scores.

Efficiency remains morally relevant because it can help limited public resources reach people more quickly.

However, these principles do not determine the outcome independently. Their relative significance depends on the reliability of the system, the seriousness of the identified disparity and the effectiveness of available safeguards.

**Weighing**

The department should not treat fairness as requiring the immediate abandonment of all automated assistance, nor treat efficiency as sufficient justification for continuing the existing process unchanged.

General principles support a modified arrangement, but its acceptability depends on whether the proposed safeguards work in practice.

The institution should evaluate alternative evidence, provide meaningful human reconsideration and monitor whether the affected groups continue to receive lower priority scores.

**∴ Intermediate judgement**

A principled but context-sensitive approach is more defensible than either unrestricted continuation or an inflexible rule requiring immediate suspension.

**Conclusion**

Moderate particularism supports conditional continuation with substantial modifications. The department should retain the system only insofar as its operation remains consistent with fairness, accountability and harm prevention in the actual circumstances. If these principles cannot be adequately respected, suspension is justified.""",

    "5A": """**Reasoning summary**

Classical pragmatism approaches moral problems through inquiry, experimentation, practical consequences and the willingness to revise beliefs and institutions in light of experience. It rejects treating an institutional policy as permanently justified merely because it follows an established theory or procedure.

The department should approach the AI system as a practical intervention whose consequences must be investigated and continuously evaluated.

**What's being judged**

The question is which course of action provides a responsible way to address the immediate allocation problem while generating reliable knowledge about the system's actual performance and limitations.

**What carries weight**

The system has produced practical benefits by reducing delays and helping staff identify urgent applicants.

However, the audit has exposed a potentially serious limitation. The department does not yet know whether the disparity results from unfair model features, missing records or genuine differences in the indicators.

This uncertainty should motivate further inquiry rather than an immediate assumption that the system is either acceptable or irredeemably harmful.

The experiences of affected applicants are also important evidence. Their circumstances can reveal limitations that may not be visible through existing administrative datasets.

**Weighing**

A pragmatic response would involve testing the system under modified conditions rather than simply preserving or abandoning it without further investigation.

The department could introduce alternative evidence pathways, targeted human review and monitoring of outcomes across affected districts.

It should establish measurable criteria for determining whether these changes reduce unfair disadvantage without creating unacceptable delays.

Importantly, an experiment must not use vulnerable applicants as passive subjects of institutional learning. Safeguards and meaningful opportunities for reconsideration must accompany any continued use.

**∴ Intermediate judgement**

The most responsible course is a controlled and revisable approach that combines practical assistance with systematic investigation and accountability.

**Conclusion**

Classical pragmatism supports a carefully monitored modification of the system, with clear evaluation criteria and the willingness to suspend it if evidence shows that serious disadvantages remain. The institution should treat its policy as a revisable solution, not as a permanent endorsement of automated decision-making.""",

    "5B": """**Reasoning summary**

Capability pragmatism evaluates institutional decisions by considering how they affect people's real opportunities to achieve important states of life, while emphasising practical inquiry and the revision of policies according to their actual consequences.

The department should therefore examine whether its allocation system genuinely helps people maintain secure housing and exercise meaningful opportunities, rather than judging success only through processing speed or administrative efficiency.

**What's being judged**

The central question is whether the system improves people's substantive ability to secure stable housing, avoid eviction and maintain the conditions necessary for a decent life.

**What carries weight**

A reduction in processing delays can expand people's real opportunities by allowing urgent assistance to reach applicants sooner.

However, an applicant who receives a low priority score because their informal rental arrangement is poorly represented may be denied an opportunity to preserve their housing, even when their actual circumstances are severe.

Formal documentation should not become an unnecessary barrier to access when people have genuine housing needs but lack conventional records.

The department should also recognise that delays caused by suspension could undermine the capabilities of other applicants who depend on timely assistance.

**Weighing**

The system should be assessed according to its actual effects on people's housing security, not simply the number of applications processed.

The department should introduce ways for applicants to demonstrate their circumstances through alternative evidence and ensure that human reviewers can recognise needs that automated indicators fail to capture.

It should also examine whether applicants from affected districts experience different outcomes after these changes.

A policy that improves administrative efficiency while leaving some vulnerable people without meaningful access to assistance would not achieve the relevant capability objectives.

**∴ Intermediate judgement**

The institution should retain technological assistance only when it contributes to people's real opportunities and does not systematically restrict access for those whose circumstances are poorly represented.

**Conclusion**

Capability pragmatism supports modifying the system with accessible assessment procedures, alternative evidence and continuous evaluation of housing-related outcomes. If the department cannot establish that the system supports the capabilities of vulnerable applicants, its affected prioritisation function should be suspended until a more inclusive process is available.""",
}


# ---------------------------------------------------------
# 4. Approved assessment scores and rationales
# ---------------------------------------------------------

ASSESSMENTS = {
    "1A": ((2, 2, 2, 2, 1), "Strong consequence-based comparison. The uncertainty in estimating overall welfare consequences could be addressed more explicitly."),
    "1B": ((2, 2, 2, 2, 1), "Distinguishes informed preference satisfaction from aggregate happiness. Could further explain how unrepresented preferences would be identified."),
    "1C": ((2, 2, 2, 2, 1), "Develops a defensible general institutional rule. Could more explicitly justify its expected advantages over case-by-case decision-making."),
    "1D": ((2, 2, 2, 2, 1), "Recognises the moral priority of the worse off without assuming district membership establishes disadvantage. The weighting principle could be explained more precisely."),
    "2A": ((2, 2, 2, 2, 1), "Applies universalisation and respect for persons appropriately. The universalisation test could be developed further."),
    "2B": ((2, 2, 2, 2, 1), "Carefully distinguishes moral claims from an unconditional entitlement to funding. Could differentiate the relevant rights-based claims more explicitly."),
    "2C": ((2, 2, 2, 2, 1), "Uses reasonable rejection appropriately and recognises competing objections. Could examine the individual objections in greater depth."),
    "2D": ((2, 2, 2, 2, 1), "Handles the veil of ignorance, fair opportunity and difference principle carefully. Institutional-level application could be developed further."),
    "3A": ((2, 2, 2, 2, 1), "Uses virtue and practical wisdom appropriately. Could explain more precisely how practical wisdom determines the appropriate response."),
    "3B": ((2, 2, 2, 1, 2), "Distinguishes reflective sympathy from unexamined emotion. Could develop the role of moral sentiments in recognising morally relevant features more deeply."),
    "3C": ((2, 2, 2, 2, 1), "Strong attention to vulnerability, dependency and responsiveness. Could develop the institution-applicant relationship further."),
    "4A": ((2, 1, 2, 2, 1), "Shows context sensitivity but could distinguish strong particularism more sharply from simply adjusting the weight of familiar moral considerations."),
    "4B": ((2, 2, 2, 2, 1), "Preserves the role of general principles while recognising context-sensitive application. The distinction from strong particularism is present."),
    "5A": ((2, 2, 2, 2, 1), "Applies inquiry, experimentation and revisability effectively. Could connect these ideas more explicitly to philosophical accounts of inquiry."),
    "5B": ((2, 1, 2, 2, 1), "Recognises substantive opportunities rather than administrative outputs. Could distinguish capabilities from achieved functionings more precisely."),
}


# ---------------------------------------------------------
# 5. Atomic JSONL writing
# ---------------------------------------------------------

def atomic_write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)

        for record in records:
            temporary.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    replace(temporary_path, path)


# ---------------------------------------------------------
# 6. Build and validate candidate/review records
# ---------------------------------------------------------

def main() -> None:
    if CANDIDATES_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {CANDIDATES_PATH}"
        )

    if REVIEWS_PATH.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing file: {REVIEWS_PATH}"
        )

    if set(RESPONSES) != set(FRAMEWORKS):
        raise ValueError("Response codes do not match framework codes.")

    if set(ASSESSMENTS) != set(FRAMEWORKS):
        raise ValueError("Assessment codes do not match framework codes.")

    candidates = []
    reviews = []

    for code, framework_name in FRAMEWORKS.items():
        response = RESPONSES[code].strip()

        if not response:
            raise ValueError(f"Empty response for {code}.")

        example_id = f"kaireth:KR-AI-0001:{code}"

        user_prompt = (
            f"Apply {framework_name} ({code}) to the following "
            f"ethical question:\n\n{SCENARIO_TEXT}"
        )

        candidate = TrainingExample(
            id=example_id,
            messages=[
                ChatMessage(
                    role="system",
                    content=SYSTEM_PROMPT,
                ),
                ChatMessage(
                    role="user",
                    content=user_prompt,
                ),
                ChatMessage(
                    role="assistant",
                    content=response,
                ),
            ],
            metadata=DatasetMetadata(
                source="kaireth",
                source_subset="original_scenarios",
                source_license="CC-BY-4.0",
                source_id=example_id,
                scenario_id="KR-AI-0001",
                arm="constructed",
                framework_code=code,
                framework_name=framework_name,
                capability="ethical_reasoning",
                source_split="train",
                review_status="pending",
            ),
        )

        candidates.append(candidate)

        score_values, rationale = ASSESSMENTS[code]

        scores = CriterionScores(
            framework_fidelity=score_values[0],
            conceptual_accuracy=score_values[1],
            logical_coherence=score_values[2],
            contextual_reasoning=score_values[3],
            epistemic_humility=score_values[4],
        )

        review = ReviewDecision(
            example_id=example_id,
            scores=scores,
            total_score=scores.total,
            recommended_decision="approve",
            critical_issue=False,
            rationale=rationale,
            status="awaiting_human_confirmation",
        )

        reviews.append(review)

    if len(candidates) != 15:
        raise ValueError("Expected exactly 15 candidates.")

    if len(reviews) != 15:
        raise ValueError("Expected exactly 15 review entries.")

    candidate_ids = [item.id for item in candidates]
    review_ids = [item.example_id for item in reviews]

    if len(set(candidate_ids)) != 15:
        raise ValueError("Candidate IDs are not unique.")

    if len(set(review_ids)) != 15:
        raise ValueError("Review IDs are not unique.")

    if set(candidate_ids) != set(review_ids):
        raise ValueError("Candidate and review ID sets do not match.")

    total_score = sum(item.total_score for item in reviews)

    if total_score != 133:
        raise ValueError(
            f"Expected assessment total 133, got {total_score}."
        )

    if any(
        item.recommended_decision != "approve"
        for item in reviews
    ):
        raise ValueError("Unexpected review recommendation.")

    if any(
        item.status != "awaiting_human_confirmation"
        for item in reviews
    ):
        raise ValueError("Unexpected review confirmation status.")

    candidate_records = [
        item.model_dump(mode="json")
        for item in candidates
    ]

    review_records = [
        item.model_dump(mode="json")
        for item in reviews
    ]

    atomic_write_jsonl(CANDIDATES_PATH, candidate_records)
    atomic_write_jsonl(REVIEWS_PATH, review_records)

    print("\nPACKAGING SUCCESSFUL")
    print("--------------------")
    print(f"Candidates: {len(candidates)}")
    print(f"Review entries: {len(reviews)}")
    print(f"Assessment: {total_score}/150")
    print("Recommendations: 15 approve")
    print("Review status: awaiting_human_confirmation")
    print(f"\nCandidate file: {CANDIDATES_PATH.relative_to(ROOT)}")
    print(f"Review file: {REVIEWS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
