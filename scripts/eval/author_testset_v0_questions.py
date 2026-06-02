#!/usr/bin/env python3
"""Write the 90 hand-authored LEGALBENCH-style questions for testset_v0."""

from __future__ import annotations

import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SLOTS_PATH = REPO_ROOT / "data_processed" / "testset" / "testset_v0_slots.jsonl"
QUESTIONS_MD_PATH = REPO_ROOT / "data_processed" / "testset" / "testset_v0_questions.md"


QUESTIONS = {
    "employment": {
        "fact_definition": [
            "Milloin työstä tehtyä sopimusta pidetään työsopimuksena eikä esimerkiksi pelkkänä toimeksiantona?",
            "Mitä työajalla tarkoitetaan työaikalaissa?",
            "Mitä vuosilomalaissa tarkoitetaan täydellä lomanmääräytymiskuukaudella?",
            "Mikä on työturvallisuuslain päätarkoitus työpaikalla?",
            "Mitä yhdenvertaisuuslaissa tarkoitetaan syrjinnällä?",
            "Milloin määräaikainen työsopimus katsotaan käytännössä toistaiseksi voimassa olevaksi?",
        ],
        "statute_localization": [
            "Mistä laista pitäisi etsiä säännökset varallaolosta ja siitä, milloin sitä voidaan käyttää?",
            "Missä laissa säädetään vuosiloman ansainnasta ja siitä, montako lomapäivää työntekijälle kertyy?",
            "Minkä lain puolelta tarkistetaan työnantajan yleinen velvollisuus huolehtia työpaikan turvallisuudesta?",
            "Jos epäilen työpaikalla syrjintää, mistä laista kannattaa ensin etsiä yleiset syrjintäkiellot ja oikeussuojan peruslähtökohdat?",
            "Mistä laista etsin säännökset koeajasta, sen pituudesta ja koeaikapurun rajoista?",
            "Missä laissa säädetään ylityöstä, lisätyöstä ja lepoajoista?",
        ],
        "grounded_answer": [
            "Jos työntekijä on ollut pitkään poissa esimerkiksi sairauden vuoksi, miten poissaolo voi vaikuttaa vuosiloman kertymiseen lain näkökulmasta?",
            "Työpaikalla on havaittu selvä tapaturmavaara, mutta asiasta ei ole annettu ohjeita. Mitä velvollisuuksia työnantajalla on lain mukaan?",
            "Työpaikan käytäntö näyttää suosivan yhtä työntekijäryhmää ilman selvää perustetta. Miten tilannetta pitäisi arvioida yhdenvertaisuuslain perusteella?",
            "Työsopimus tehtiin suullisesti ja työsuhde jäi muutenkin epäselvästi dokumentoiduksi. Miten asiaa pitäisi arvioida työsopimuslain näkökulmasta?",
            "Minulle on sovittu kotona tehtävä varallaolo iltaisin. Voidaanko varallaolosta sopia vapaasti, vai asettaako laki sille ehtoja?",
            "Olen ollut työnantajalla vasta melko lyhyen ajan. Miten lain perusteella arvioidaan, kuinka paljon vuosilomaa minulle ehtii kertyä?",
        ],
        "scenario_application": [
            "Teen vuokratyötä tehtaassa ja työolosuhteet tuntuvat vaarallisilta. Kenen vastuista minun pitäisi tarkistaa säännökset?",
            "Työhaastattelussa minulta kysyttiin terveydentilasta ja perhesuunnitelmista. Voiko tällainen menettely olla yhdenvertaisuuslain kannalta ongelmallista?",
            "Minut palkattiin kuuden kuukauden määräaikaiseen työsuhteeseen ilman, että työnantaja kertoi mitään syytä määräaikaisuudelle. Mihin pitäisi kiinnittää huomiota lain kannalta?",
            "Mun työnantaja pyytää mua jäämään työpäivän jälkeen kahdeksi tunniksi lisää melkein joka viikko. Mitä mun pitäisi tarkistaa lain kannalta?",
            "Mä oon ollut saman työnantajan palveluksessa alle vuoden. Miten mun pitäisi arvioida, montako lomapäivää mulle kertyy?",
            "Työpaikalla käytetään vanhoja koneita, joihin ei ole annettu kunnollista perehdytystä. Mitä työturvallisuuslain kysymyksiä tilanteessa pitäisi selvittää ensin?",
        ],
        "temporal_sensitivity": [
            "Jos työnhakija vetoaa vanhoihin käsityksiin syrjinnästä, mistä laista pitäisi tarkistaa nykyinen yhdenvertaisuusarvioinnin kehikko?",
            "Työnantaja ja työntekijä tekevät useita määräaikaisia sopimuksia vuosien aikana. Mistä laista tarkistetaan, lasketaanko työsuhde-etuuksia varten koko kesto yhteen?",
            "Työaikalaki uudistui vuonna 2019. Jos haluan tarkistaa nykyiset säännöt varallaolosta, pitäisikö minun lukea vanhaa vai nykyistä työaikalakia?",
            "Milloin vuosiloman kertymistä arvioidaan lomanmääräytymisvuoden perusteella, ja miksi ajanjakson oikea rajaus on työntekijälle tärkeä?",
            "Jos työpaikan riskienarviointi on tehty vuosia sitten eikä työmenetelmiä ole sen jälkeen päivitetty, edellyttääkö työturvallisuuslaki arvioinnin pitämistä ajan tasalla myös myöhemmin?",
            "Jos rekrytointitilannetta arvioidaan nyt, miksi kannattaa tarkistaa juuri nykyinen yhdenvertaisuuslaki eikä nojata vanhoihin käytäntöihin?",
        ],
    },
    "housing": {
        "fact_definition": [
            "Milloin sopimusta pidetään lain tarkoittamana asuinhuoneiston vuokrasopimuksena?",
            "Mitä asunto-osakeyhtiölaissa tarkoitetaan osakehuoneistolla?",
            "Mitä asuntokauppalaissa yleensä tarkoitetaan uudella asunnolla?",
            "Mitä asumisoikeus tarkoittaa lain näkökulmasta?",
            "Kuka voi olla asuntosäästäjä uuden asuntosäästöjärjestelmän lain mukaan?",
            "Mitä valtiontakauksella tarkoitetaan asuntolainan valtiontakauksesta annetussa laissa?",
        ],
        "statute_localization": [
            "Mistä laista tarkistan, mitä osakehuoneistolla tarkoitetaan ja miten huoneisto voidaan luovuttaa toisen käyttöön?",
            "Missä laissa säädetään uuden asunnon kauppaan liittyvästä ostajan suojasta ja virhevastuusta?",
            "Jos haluan selvittää, miten asumisoikeusasunto toimii ja miten asumisoikeus saadaan, mistä laista aloitan?",
            "Mistä laista pitäisi etsiä nykyiset säännöt ASP-säästämisen aloittamisesta ja asuntosäästötalletuksista?",
            "Missä laissa säädetään valtiontakauksen ehdoista tavalliselle asuntolainalle?",
            "Minkä lain puolelta tarkistetaan vuokrasopimuksen kirjallisuusvaatimus ja sen vaikutus sopimuksen kestoon?",
        ],
        "grounded_answer": [
            "Asunnon ostaja huomaa kaupanteon jälkeen puutteen, jota ei ollut selvästi tuotu esiin ennen kauppaa. Miten asiaa pitäisi arvioida asuntokauppalain näkökulmasta?",
            "Henkilö harkitsee asumisoikeusasuntoa mutta ei ymmärrä, onko kyse omistamisesta vai vuokraamisesta. Miten laki jäsentää asumisoikeuden?",
            "Nuori haluaa aloittaa ASP-säästämisen ensimmäistä asuntoa varten. Mitä lain kannalta pitäisi tarkistaa jo säästämisen alussa?",
            "Asunnon ostaja kysyy, voiko osa lainasta olla valtion takaama. Mitä lain perusteella pitäisi ensin selvittää?",
            "Vuokrasopimus tehtiin vain suullisesti. Vaikuttaako tämä siihen, onko sopimus määräaikainen vai toistaiseksi voimassa oleva?",
            "Asunto-osakeyhtiössä osakkeenomistaja haluaa antaa huoneistonsa toisen henkilön käyttöön. Mitä lain peruskysymyksiä tästä pitäisi tarkistaa?",
        ],
        "scenario_application": [
            "Perhe pohtii asumisoikeusasuntoa, mutta ei tiedä, miten oikeus asuntoon syntyy ja mitä omistaja saa määrätä. Mitä asioita pitäisi tarkistaa laista?",
            "Nuori aikuinen haluaa säästää ensimmäiseen asuntoonsa ASP-järjestelmässä. Mitä lain kannalta pitää varmistaa jo ennen ensimmäisiä talletuksia?",
            "Olen ostamassa ekaa asuntoa, ja pankki mainitsi valtiontakauksen mahdollisuudesta. Mitä mun pitää tarkistaa ennen kuin tiedän, voiko takaus tulla kyseeseen?",
            "Vuokranantaja tekee saman vuokralaisen kanssa kolme peräkkäistä kolmen kuukauden sopimusta. Miten tilanteen oikeudellista luonnetta pitäisi arvioida?",
            "Taloyhtiössä osakas vuokraa huoneistonsa eteenpäin, ja hallitus pohtii, mitä oikeuksia ja rajoja tähän liittyy. Mistä näkökulmasta asiaa pitäisi tarkastella?",
            "Ostin uuden asunnon, ja kaupanteon jälkeen huomasin puutteen, josta ei puhuttu myyntiaineistossa. Mitä mun pitäisi selvittää ensin lain kannalta?",
        ],
        "temporal_sensitivity": [
            "ASP-järjestelmän sääntely muuttui vuonna 2025. Jos nuori aloittaa säästämisen nyt, miksi juuri uusi laki pitää tarkistaa?",
            "Asuntolainan valtiontakausta koskeva laki tuli voimaan vuonna 2025. Jos lainatarjous perustuu vanhaan käytäntöön, mistä pitää tarkistaa nykyiset takaussäännöt?",
            "Jos vuokrasopimus on tehty useita kertoja peräkkäin lyhyeksi määräajaksi, missä vaiheessa tilannetta on arvioitava kuin toistaiseksi voimassa olevaa sopimusta?",
            "Asunto-osakeyhtiölaki uudistui vuonna 2009. Jos haluan tarkistaa nykyiset säännöt osakehuoneistosta, kumpaa lakia pitäisi käyttää: vuoden 1991 vai vuoden 2009 lakia?",
            "Kun asuntokauppaa arvioidaan, miksi on tärkeää erottaa, koskeeko kysymys uuden asunnon vai käytetyn asunnon kauppaa juuri kaupantekohetkellä?",
            "Asumisoikeusasunnoista säädetään nykyään vuoden 2021 laissa. Jos käytössä on vanhoja ohjeita, mistä pitäisi tarkistaa tämänhetkinen sääntely?",
        ],
    },
    "welfare": {
        "fact_definition": [
            "Mitä toimeentulotuki on lain mukaan ja mikä on sen perusajatus?",
            "Mitä työttömyysetuuksia työttömyysturvalaissa tarkoitetaan?",
            "Mitä sairausvakuutuslain mukaan voidaan korvata vakuutetulle?",
            "Mitä sosiaalihuoltolain asiakkaan etu käytännössä tarkoittaa lain tasolla?",
            "Kenelle kansaneläkelain etuudet on lähtökohtaisesti tarkoitettu?",
            "Mikä on vammaispalvelulain päätarkoitus?",
        ],
        "statute_localization": [
            "Mistä laista pitäisi etsiä säännökset siitä, milloin työtön voi saada peruspäivärahaa tai työmarkkinatukea?",
            "Minkä lain puolelta tarkistetaan sairauden hoitokulujen korvaukset ja lyhytaikaisen työkyvyttömyyden aikainen turva?",
            "Missä laissa säädetään sosiaalihuollon yleisistä periaatteista ja asiakkaan edun ensisijaisuudesta?",
            "Mistä laista tarkistan Suomessa asumiseen perustuvat kansaneläke-etuudet?",
            "Jos haluan selvittää vammaisen henkilön palvelutarpeen arviointia ja asiakassuunnitelmaa, mistä laista aloitan?",
            "Minkä lain puolelta pitäisi tarkistaa lastensuojelun keskeiset periaatteet ja viranomaisten vastuut?",
        ],
        "grounded_answer": [
            "Vakuutettu kysyy, kattaako sairausvakuutus sekä hoitokuluja että työkyvyttömyyden aiheuttamaa ansionmenetystä. Mitä laki tästä lähtee turvaamaan?",
            "Sosiaalipalvelua tarvitseva asiakas kokee, ettei hänen etuaan ole arvioitu kunnolla. Mitä sosiaalihuoltolain yleisistä periaatteista pitäisi tarkistaa?",
            "Henkilö pohtii, ratkaiseeko kansaneläke-etuuksissa Suomessa asuminen vai jokin muu kriteeri. Miten asia pitäisi jäsentää lain perusteella?",
            "Vammainen henkilö tarvitsee useita palveluja samanaikaisesti. Miten lain perusteella pitäisi ymmärtää palvelutarpeen arvioinnin ja asiakassuunnitelman merkitys?",
            "Lasta koskevassa huolessa vedotaan siihen, että viranomaisten pitäisi toimia lapsen edun mukaisesti. Miten lastensuojelulain yleiset periaatteet ohjaavat asian arviointia?",
            "Henkilö hakee toimeentulotukea, vaikka hänellä on jonkin verran omia tuloja. Miten lain perusteella arvioidaan, onko hänellä silti oikeus tukeen?",
        ],
        "scenario_application": [
            "Ikääntynyt henkilö tarvitsee useita sosiaalipalveluja, mutta päätöksenteko tuntuu hajanaiselta. Mitä sosiaalihuoltolain näkökulmasta pitäisi tarkistaa asiakkaan edun toteutumisesta?",
            "Suomeen muuttanut henkilö kysyy heti kansaneläke-etuuksista. Mitä lain kannalta pitäisi arvioida ennen kuin etuuksista voi sanoa mitään?",
            "Tarvitsen vammaispalveluja nopeasti, mutta mulle ei ole vielä tehty asiakassuunnitelmaa. Mitä mun pitäisi tarkistaa lain mukaisesta menettelystä?",
            "Koulussa herää vakava huoli lapsen turvallisuudesta kotona. Mitä lastensuojelulain kannalta pitäisi selvittää ennen kuin asiasta voidaan tehdä johtopäätöksiä?",
            "Perheellä ei enää riitä rahat ruokaan ja vuokraan, mutta he eivät tiedä, onko toimeentulotuki tarkoitettu juuri tällaiseen tilanteeseen. Mitä pitäisi arvioida ensin?",
            "Jätin työnhakusuunnitelman päivittämättä ja kieltäydyin yhdestä palvelusta. Mitä tämä voi tarkoittaa mun työttömyysetuuden kannalta?",
        ],
        "temporal_sensitivity": [
            "Jos henkilön asuminen Suomessa on muuttunut vuosien varrella, miksi kansaneläkeasioissa juuri asumisen ajankohta on olennainen?",
            "Vammaispalvelulaki uudistui vuonna 2023. Jos joku vetoaa vanhoihin käytäntöihin, mistä pitäisi tarkistaa tämänhetkinen sääntely?",
            "Lastensuojelulaki uudistui vuonna 2007. Jos joku vetoaa vanhan lain aikaisiin käytäntöihin, mistä pitäisi tarkistaa nykyiset periaatteet?",
            "Jos toimeentulotukihakemus koskee menoja usealta eri kuukaudelta, miksi tuen tarvetta täytyy arvioida juuri hakemusajankohdan tilanteen perusteella?",
            "Työttömyysturvaan tehtiin poikkeusmuutoksia esimerkiksi covid-19-aikana. Jos arvioin tämän päivän oikeutta etuuteen, miksi vanhoihin väliaikaisiin sääntöihin ei voi tukeutua sellaisenaan?",
            "Kun sairausvakuutuksesta haetaan korvausta työkyvyttömyyden ajalta, miksi etuuden ajallinen kesto on ratkaiseva lain soveltamisessa?",
        ],
    },
}


LEGALBENCH_NOTE = (
    "Hand-authored in a LEGALBENCH-style spirit: realistic, natural Finnish phrasing; "
    "not a light rewrite of a training template; intended to probe legal reasoning "
    "rather than simple recall."
)


def load_slots() -> list[dict]:
    rows = []
    with SLOTS_PATH.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def write_slots(rows: list[dict]) -> None:
    with SLOTS_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_questions_md(rows: list[dict]) -> str:
    domain_labels = {}
    bucket_labels = {}
    grouped: dict[str, dict[str, list[dict]]] = {}
    for row in rows:
        grouped.setdefault(row["domain"], {}).setdefault(row["question_type"], []).append(row)
        domain_labels[row["domain"]] = row["domain_zh"]
        bucket_labels[row["question_type"]] = row["question_type_zh"]

    lines = [
        "# Finlex testset v0 questions",
        "",
        "These are the 90 hand-authored v0 questions written in a LEGALBENCH-style spirit.",
        "",
    ]
    for domain, buckets in grouped.items():
        lines.append(f"## {domain_labels[domain]} (`{domain}`)")
        lines.append("")
        for bucket, items in buckets.items():
            lines.append(f"### {bucket_labels[bucket]} (`{bucket}`)")
            lines.append("")
            for item in sorted(items, key=lambda row: row["question_index_in_bucket"]):
                lines.append(
                    f"{item['question_index_in_bucket']}. `{item['id']}` {item['question_fi']}"
                )
            lines.append("")
    return "\n".join(lines) + "\n"


def main() -> None:
    rows = load_slots()

    counters = {
        domain: {bucket: 0 for bucket in bucket_questions}
        for domain, bucket_questions in QUESTIONS.items()
    }

    for row in rows:
        domain = row["domain"]
        bucket = row["question_type"]
        idx = counters[domain][bucket]
        try:
            question = QUESTIONS[domain][bucket][idx]
        except (KeyError, IndexError) as exc:
            raise SystemExit(
                f"Missing question for domain={domain}, bucket={bucket}, idx={idx}"
            ) from exc

        row["question_fi"] = question
        row["status"] = "question_drafted"
        row["authoring_notes"] = (
            f"{LEGALBENCH_NOTE} Seed law: {row['seed_law_number']} {row['seed_law_title']}."
        )
        counters[domain][bucket] += 1

    for domain, bucket_questions in QUESTIONS.items():
        for bucket, questions in bucket_questions.items():
            if counters[domain][bucket] != len(questions):
                raise SystemExit(
                    f"Question count mismatch for {domain}/{bucket}: "
                    f"{counters[domain][bucket]} vs {len(questions)}"
                )

    write_slots(rows)
    QUESTIONS_MD_PATH.write_text(build_questions_md(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
