from __future__ import annotations

# 30 NSFW-категорий для сортировки взрослого видео (18+).
# Все формулировки описывают только взрослых людей и рассчитаны на
# покадровую zero-shot классификацию SigLIP/CLIP (гибрид с X-CLIP).
NSFW_ACTION_ITEMS: list[dict] = [
    {
        "id": "nude",
        "label": "обнажённое тело",
        "nsfw": True,
        "prompts": [
            "a fully naked adult woman with no clothes on",
            "a nude adult posing completely naked for the camera",
            "a naked adult body showing bare skin",
            "an adult completely undressed and nude",
        ],
    },
    {
        "id": "tits_drop",
        "label": "дроп титек / показывает грудь",
        "nsfw": True,
        "prompts": [
            "an adult woman lifting her shirt to show her bare breasts",
            "a woman pulling down her top and flashing her breasts",
            "an adult flashing her naked breasts at the camera",
            "a shirt lift revealing bare breasts",
        ],
    },
    {
        "id": "tits",
        "label": "грудь / акцент на груди",
        "nsfw": True,
        "prompts": [
            "a close-up of a woman's large bare breasts",
            "an adult woman with deep cleavage in a low-cut top",
            "a woman touching and squeezing her bare breasts",
            "the camera focused on a woman's breasts",
        ],
    },
    {
        "id": "ass",
        "label": "попка / ягодицы",
        "nsfw": True,
        "prompts": [
            "a close-up of a naked woman's bare butt",
            "an adult woman bending over and showing her ass",
            "a woman in a thong showing her buttocks",
            "an adult showing her bare ass to the camera",
        ],
    },
    {
        "id": "pussy",
        "label": "киска / промежность",
        "nsfw": True,
        "prompts": [
            "a close-up of an adult woman's bare pussy",
            "a naked woman spreading her legs showing her vagina",
            "an explicit view between a woman's legs",
            "naked female genitals exposed",
        ],
    },
    {
        "id": "lingerie",
        "label": "бельё / эротика",
        "nsfw": True,
        "prompts": [
            "an adult woman posing in sexy lingerie",
            "a woman wearing a lace bra and panties",
            "an erotic photoshoot in underwear",
            "an adult model in a bikini or lingerie",
        ],
    },
    {
        "id": "striptease",
        "label": "стриптиз / раздевание",
        "nsfw": True,
        "prompts": [
            "an adult woman taking off her clothes",
            "a striptease performance on stage",
            "a woman undressing and removing her bra",
            "an adult stripping naked in front of the camera",
        ],
    },
    {
        "id": "sex",
        "label": "секс",
        "nsfw": True,
        "prompts": [
            "an adult man and woman having sex",
            "a couple having sexual intercourse",
            "a man penetrating a woman in bed",
            "an explicit heterosexual sex scene",
        ],
    },
    {
        "id": "oral",
        "label": "оральный секс",
        "nsfw": True,
        "prompts": [
            "a woman performing oral sex on a man",
            "a blowjob scene with an adult couple",
            "a woman licking and sucking a man's penis",
            "an explicit fellatio close-up",
        ],
    },
    {
        "id": "masturbation",
        "label": "мастурбация",
        "nsfw": True,
        "prompts": [
            "an adult woman masturbating with her hand",
            "a person touching themselves sexually",
            "a solo masturbation scene in bed",
            "a woman rubbing her pussy",
        ],
    },
    {
        "id": "fingering",
        "label": "ласки пальцами",
        "nsfw": True,
        "prompts": [
            "a close-up of fingers rubbing a woman's pussy",
            "an adult woman fingering herself",
            "a man fingering a woman between her legs",
            "a hand stimulating a woman's clitoris",
        ],
    },
    {
        "id": "dildo",
        "label": "секс-игрушки / дилдо",
        "nsfw": True,
        "prompts": [
            "a woman using a dildo on herself",
            "an adult inserting a sex toy into her pussy",
            "a vibrator pressed against a woman's genitals",
            "a dildo penetration close-up",
        ],
    },
    {
        "id": "handjob",
        "label": "ручная стимуляция",
        "nsfw": True,
        "prompts": [
            "a woman stroking a man's penis with her hand",
            "an adult handjob scene",
            "a close-up of a hand masturbating a penis",
            "a woman touching a man's hard penis",
        ],
    },
    {
        "id": "titjob",
        "label": "секс между грудей",
        "nsfw": True,
        "prompts": [
            "a woman pressing her bare breasts around a penis",
            "an adult titjob with large breasts",
            "a man's penis between a woman's breasts",
            "a paizuri breast job scene",
        ],
    },
    {
        "id": "cum",
        "label": "эякуляция / сперма",
        "nsfw": True,
        "prompts": [
            "a man ejaculating on a woman's face",
            "a cumshot with semen on her face and body",
            "an adult with cum on her skin",
            "a close-up of a penis ejaculating",
        ],
    },
    {
        "id": "cunnilingus",
        "label": "куннилингус",
        "nsfw": True,
        "prompts": [
            "a man licking a woman's pussy",
            "an adult man performing oral sex on a woman",
            "cunnilingus between an adult couple",
            "a woman receiving oral sex with her legs spread",
        ],
    },
    {
        "id": "lesbian",
        "label": "лесбийский секс",
        "nsfw": True,
        "prompts": [
            "two adult women having sex together",
            "two naked women kissing and touching",
            "a lesbian couple licking each other",
            "two women scissoring in bed",
        ],
    },
    {
        "id": "gay",
        "label": "гей-секс",
        "nsfw": True,
        "prompts": [
            "two adult men having sex together",
            "two naked men kissing and touching",
            "a gay couple in an explicit sexual act",
            "two men in a homosexual sex scene",
        ],
    },
    {
        "id": "group",
        "label": "групповой секс",
        "nsfw": True,
        "prompts": [
            "three or more adults having group sex",
            "a threesome with an adult couple",
            "multiple naked adults having sex together",
            "an orgy with several adults",
        ],
    },
    {
        "id": "bdsm",
        "label": "БДСМ / связывание",
        "nsfw": True,
        "prompts": [
            "an adult woman tied up with ropes in bondage",
            "a bdsm scene with restraints and a whip",
            "an adult in leather with a collar and cuffs",
            "a bondage scene with a bound submissive adult",
        ],
    },
    {
        "id": "femdom",
        "label": "доминирование",
        "nsfw": True,
        "prompts": [
            "a dominant woman in latex standing over a man",
            "an adult dominatrix with a whip and a submissive man",
            "a femdom scene with a woman in control",
            "a woman in boots and leather dominating a man",
        ],
    },
    {
        "id": "spank",
        "label": "шлепки / порка",
        "nsfw": True,
        "prompts": [
            "a man spanking a woman's bare butt",
            "an adult being spanked over the knee",
            "a close-up of a hand slapping a bare bottom",
            "a discipline scene with spanking",
        ],
    },
    {
        "id": "latex",
        "label": "латекс / кожа",
        "nsfw": True,
        "prompts": [
            "an adult woman in a shiny latex catsuit",
            "a fetish outfit made of latex and leather",
            "a woman in tight black leather with a zipper",
            "an adult posing in shiny fetish clothing",
        ],
    },
    {
        "id": "stockings",
        "label": "чулки / колготки",
        "nsfw": True,
        "prompts": [
            "an adult woman in black stockings and a garter belt",
            "a close-up of legs in sheer pantyhose",
            "a woman wearing thigh-high stockings and lingerie",
            "a fetish photo of legs in stockings",
        ],
    },
    {
        "id": "feet",
        "label": "ступни / фут-фетиш",
        "nsfw": True,
        "prompts": [
            "a close-up of a woman's bare feet and soles",
            "an adult sucking on a woman's toes",
            "feet in stockings or high heels",
            "a foot fetish scene with bare soles",
        ],
    },
    {
        "id": "shower",
        "label": "душ / мокрая",
        "nsfw": True,
        "prompts": [
            "a naked woman showering with water on her body",
            "a wet adult woman in the bath",
            "a nude woman in a shower with soap",
            "a wet naked body in a bathroom",
        ],
    },
    {
        "id": "cosplay",
        "label": "NSFW-косплей",
        "nsfw": True,
        "prompts": [
            "an adult woman in a sexy cosplay costume",
            "an erotic cosplay photoshoot with a revealing outfit",
            "a woman dressed as a seductive fantasy character",
            "an adult roleplay costume with cleavage and stockings",
        ],
    },
    {
        "id": "nudie_selfie",
        "label": "эротическое селфи",
        "nsfw": True,
        "prompts": [
            "a naked adult woman taking a mirror selfie",
            "an explicit selfie showing bare breasts",
            "a nude selfie of an adult woman at home",
            "an adult woman filming herself naked with a phone",
        ],
    },
    {
        "id": "lapdance",
        "label": "танец у шеста / лапданс",
        "nsfw": True,
        "prompts": [
            "a woman dancing on a pole in a strip club",
            "an exotic dancer performing on a pole",
            "an adult woman giving a lap dance",
            "a seductive strip club dance on stage",
        ],
    },
    {
        "id": "twerk",
        "label": "тверк",
        "nsfw": True,
        "prompts": [
            "a woman twerking and shaking her butt",
            "an adult dancing sensually with her back to the camera",
            "a close-up of a woman twerking in shorts",
            "a sexy dance focusing on the hips and butt",
        ],
    },
]
