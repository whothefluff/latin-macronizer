from collections import defaultdict

import pytest

TAGS_BY_SPELLING_OF_THE_HUNDREDS_BUT_NONGENTI = """
ducenta         ducenti      ducenta           a-p---na- a-p---nn- a-p---nv-
ducentae        ducenti      ducentae          a-p---fn- a-p---fv-
ducentarum      ducenti      ducenta_rum       a-p---fg-
ducentas        ducenti      ducenta_s         a-p---fa-
ducenti         ducenti      ducenti_          a-p---mn- a-p---mv-
ducentis        ducenti      ducenti_s         a-p---fb- a-p---fd- a-p---mb- a-p---md- a-p---nb- a-p---nd-
ducentorum      ducenti      ducento_rum       a-p---mg- a-p---ng-
ducentos        ducenti      ducento_s         a-p---ma-
ducentum        ducenti      ducentum          a-p---mg- a-p---ng- a-s---na- a-s---nn- a-s---nv-
trecenta        trecenti     trecenta          a-p---na- a-p---nn- a-p---nv-
trecentae       trecenti     trecentae         a-p---fn- a-p---fv-
trecentarum     trecenti     trecenta_rum      a-p---fg-
trecentas       trecenti     trecenta_s        a-p---fa-
trecenti        trecenti     trecenti_         a-p---mn- a-p---mv-
trecentis       trecenti     trecenti_s        a-p---fb- a-p---fd- a-p---mb- a-p---md- a-p---nb- a-p---nd-
trecentorum     trecenti     trecento_rum      a-p---mg- a-p---ng-
trecentos       trecenti     trecento_s        a-p---ma-
trecentum       trecenti     trecentum         a-p---mg- a-p---ng- a-s---na- a-s---nn- a-s---nv-
quadringenta    quadringenti quadringenta      a-p---na- a-p---nn- a-p---nv-
quadringentae   quadringenti quadringentae     a-p---fn- a-p---fv-
quadringentarum quadringenti quadringenta_rum  a-p---fg-
quadringenti    quadringenti quadringenti_     a-p---mn- a-p---mv-
quadringentis   quadringenti quadringenti_s    a-p---fb- a-p---fd- a-p---mb- a-p---md- a-p---nb- a-p---nd-
quadringentorum quadringenti quadringento_rum  a-p---mg- a-p---ng-
quadringentos   quadringenti quadringento_s    a-p---ma-
quingenta       quingenti    qui_ngenta        a-p---na- a-p---nn- a-p---nv-
quingentae      quingenti    qui_ngentae       a-p---fn- a-p---fv-
quingentarum    quingenti    qui_ngenta_rum    a-p---fg-
quingentas      quingenti    qui_ngenta_s      a-p---fa-
quingenti       quingenti    qui_ngenti_       a-p---mn- a-p---mv- m--------
quingentis      quingenti    qui_ngenti_s      a-p---fb- a-p---fd- a-p---mb- a-p---md- a-p---nb- a-p---nd-
quingentorum    quingenti    qui_ngento_rum    a-p---mg- a-p---ng-
quingentos      quingenti    qui_ngento_s      a-p---ma-
quingentum      quingenti    qui_ngentum       a-p---mg- a-p---ng- a-s---na- a-s---nn- a-s---nv-
sescenta        sescenti     se_scenta         a-p---na- a-p---nn- a-p---nv-
sescentae       sescenti     se_scentae        a-p---fn- a-p---fv-
sescentas       sescenti     se_scenta_s       a-p---fa-
sescenti        sescenti     se_scenti_        a-p---mn- a-p---mv-
sescentis       sescenti     se_scenti_s       a-p---fb- a-p---fd- a-p---mb- a-p---md- a-p---nb- a-p---nd-
sescentorum     sescenti     se_scento_rum     a-p---mg- a-p---ng-
sescentos       sescenti     se_scento_s       a-p---ma-
sescentum       sescenti     se_scentum        a-p---mg- a-p---ng- a-s---na- a-s---nn- a-s---nv-
sexcenta        sescenti     sexcenta          a-p---na- a-p---nn- a-p---nv-
sexcentae       sescenti     sexcentae         a-p---fn- a-p---fv-
sexcentarum     sescenti     sexcenta_rum      a-p---fg-
sexcentas       sescenti     sexcenta_s        a-p---fa-
sexcenti        sescenti     sexcenti_         a-p---mn- a-p---mv- m--------
sexcentis       sescenti     sexcenti_s        a-p---fb- a-p---fd- a-p---mb- a-p---md- a-p---nb- a-p---nd-
sexcentorum     sescenti     sexcento_rum      a-p---mg- a-p---ng-
sexcentos       sescenti     sexcento_s        a-p---ma-
septingenta     septingenti  septingenta       a-p---na- a-p---nn- a-p---nv-
septingentae    septingenti  septingentae      a-p---fn- a-p---fv-
septingentarum  septingenti  septingenta_rum   a-p---fg-
septingentas    septingenti  septingenta_s     a-p---fa-
septingenti     septingenti  septingenti_      a-p---mn- a-p---mv-
septingentis    septingenti  septingenti_s     a-p---fb- a-p---fd- a-p---mb- a-p---md- a-p---nb- a-p---nd-
septingentorum  septingenti  septingento_rum   a-p---mg- a-p---ng-
septingentos    septingenti  septingento_s     a-p---ma-
octingenta      octingenti   octingenta        a-p---na- a-p---nn- a-p---nv-
octingentae     octingenti   octingentae       a-p---fn- a-p---fv-
octingentarum   octingenti   octingenta_rum    a-p---fg-
octingentas     octingenti   octingenta_s      a-p---fa-
octingenti      octingenti   octingenti_       a-p---mn- a-p---mv-
octingentis     octingenti   octingenti_s      a-p---fb- a-p---fd- a-p---mb- a-p---md- a-p---nb- a-p---nd-
octingentorum   octingenti   octingento_rum    a-p---mg- a-p---ng-
octingentos     octingenti   octingento_s      a-p---ma-
octingentum     octingenti   octingentum       a-p---mg- a-p---ng-
"""


def test_the_hundreds_are_plural_but_for_four_old_neuters():
    spellings = TAGS_BY_SPELLING_OF_THE_HUNDREDS_BUT_NONGENTI.strip().splitlines()
    expected_entries = [
        (wordform, morphtag, lemma, accented)
        for wordform, lemma, accented, *morphtags in map(str.split, spellings)
        for morphtag in morphtags
    ]
    lemmas = {lemma for _, _, lemma, _ in expected_entries}

    with open("macrons.txt", encoding="utf-8") as macrons_file:
        entries = [tuple(line.split()) for line in macrons_file]
    entries_of_the_hundreds = [entry for entry in entries if entry[2] in lemmas]

    assert sorted(entries_of_the_hundreds) == sorted(expected_entries)


@pytest.fixture(scope="module")
def lengths_by_reading():
    """The accented forms of each word form, morphtag and lemma."""
    lengths = defaultdict(set)
    with open("macrons.txt", encoding="utf-8") as macrons_file:
        for wordform, morphtag, lemma, accented in map(str.split, macrons_file):
            lengths[wordform, morphtag, lemma].add(accented)
    return lengths


@pytest.fixture(scope="module")
def lengths_by_word(lengths_by_reading):
    """The accented forms of each word form and lemma."""
    lengths = defaultdict(set)
    for (wordform, _, lemma), accented_forms in lengths_by_reading.items():
        lengths[wordform, lemma] |= accented_forms
    return lengths


@pytest.mark.parametrize(
    "wordform, lemma, lengths",
    [
        ("peliadum", "Pelias", {"Pe^li^a^dum", "Pe_li^a^dum"}),
        ("pegaseo", "Pegaseus", {"Pe_ga^se^o_", "Pe_ga^se_o_"}),
        ("senonum", "Senones", {"Se^no^num", "Se_no_num"}),
        ("arabes", "Arabs", {"A^ra^be_s", "A_ra^be_s"}),
        ("ravennae", "Ravenna", {"Ra^vennae", "Ra_vennae"}),
        ("maleae", "Malea", {"Ma^le^ae", "Ma^le_ae"}),
        ("olybrius", "Olybrius", {"O^ly_brius", "O_ly^brius"}),
        ("haedinus", "haedinus", {"haedi^nus", "haedi_nus"}),
        ("glomus", "glomus", {"glo^mus", "glo_mus"}),
        ("euge", "euge", {"euge", "euge_"}),
        ("fulgeret", "fulgeo", {"fulge_ret", "fulgeret"}),
        ("potitur", "potior", {"po^ti^tur", "po^ti_tur"}),
        ("serum", "serum", {"serum", "se_rum"}),
        ("gradivo", "Gradivus", {"Gra_di_vo_", "Gradi_vo_"}),
        ("gradiuo", "Gradivus", {"Gra_di_vo_", "Gradi_vo_"}),
        ("librariae", "libraria", {"li^bra_ri^ae", "li_bra_ri^ae"}),
    ],
)
def test_a_word_with_two_lengths_has_both(lengths_by_word, wordform, lemma, lengths):
    assert lengths_by_word[wordform, lemma] == lengths


@pytest.mark.parametrize(
    "wordform, lemma, accented",
    [
        ("exoritur", "exorior", "exoritur"),
        ("inmoritur", "inmorior", "inmo^ritur"),
        ("conmoritur", "conmorior", "conmo^ritur"),
        ("trojam", "Troja", "Tro_jam"),
        ("trojanus", "Troianus", "Tro_ja_nus"),
        ("trojugenae", "Trojugena", "Tro_ju^ge^nae"),
        ("gradivum", "Gradivus", "Gra_di_vum"),
        ("iesu", "Iesus", "I^e_su_"),
        ("eliam", "Elia", "E_li_am"),
    ],
)
def test_a_word_with_one_length_has_no_other(
    lengths_by_word, wordform, lemma, accented
):
    assert lengths_by_word[wordform, lemma] == {accented}


@pytest.mark.parametrize(
    "wordform, morphtag, lemma, lengths",
    [
        ("appendere", "v--pna---", "appendo", {"appendere"}),
        ("appendere", "v2sfip---", "appendo", {"appende_re"}),
        ("eremi", "n-s---mg-", "eremus", {"e^re^mi_", "e^re_mi_"}),
        ("eremi", "n-p---mn-", "eremus", {"e^re_mi_"}),
        ("librariorum", "n-p---mg-", "librarius", {"li^bra_rio_rum", "li_bra_rio_rum"}),
        ("librari", "n-s---mg-", "librarius", {"li^bra_ri_", "li_bra_ri_"}),
    ],
)
def test_a_reading_has_its_own_lengths(
    lengths_by_reading, wordform, morphtag, lemma, lengths
):
    assert lengths_by_reading[wordform, morphtag, lemma] == lengths


def test_colloque_is_no_imperative_of_the_deponent_colloquor(lengths_by_word):
    assert lengths_by_word["colloque", "colloquor"] == set()
