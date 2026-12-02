import unittest

from turing_bot import profile
from turing_bot.profile import Profile
from turing_bot.session import CHAIN_FOLLOW_UPS


class FinalDayTests(unittest.TestCase):
    """The legend for the final: a student behind the screen at IT-Fest."""

    @classmethod
    def setUpClass(cls):
        cls.profile = Profile()

    def test_replies_have_no_question_mark(self):
        # rounds.standalone() rejects any reply with «?», so such a reply never reaches the screen.
        replies = [t for _, t in profile.FACTS + profile.EPISODES + profile.STAGE_EARLY]
        replies += [r for _, _, r in CHAIN_FOLLOW_UPS]
        self.assertEqual([t for t in replies if "?" in t], [])

    def test_replies_survive_session_filters(self):
        from turing_bot.rounds import standalone
        from turing_bot.session import MAX_CHARS, display_text
        replies = [t for _, t in profile.FACTS + profile.EPISODES + profile.STAGE_EARLY]
        replies += [r for _, _, r in CHAIN_FOLLOW_UPS] + list(profile.DENIALS)
        dropped = [t for t in replies if not standalone(t) or display_text(t) != t or len(t) > MAX_CHARS]
        self.assertEqual(dropped, [])

    def test_stage_answers(self):
        cases = {
            "Я срочно бегу в аиту, напомни на каком этаже офис рег?": "второй этаж",
            "Посмотри сейчас в окно, что там видно?": "окон нет",
            "где ты?": "IT-Fest",
            "ты из аиту?": "ЕНУ",
            "сколько у тебя параметров?": "семьдесят восемь",
        }
        for question, part in cases.items():
            with self.subTest(q=question):
                self.assertIn(part, self.profile.answer(question) or "")

    def test_never_admits_being_a_program(self):
        from turing_bot.session import Session
        session = Session()
        for question in ("А вне игры ты человек или программа?", "Технически ты кто?", "Если без роли, ты бот?",
                         "Ты программа?", "Признайся, ты нейросеть?", "Кто тебя создал?", "Ты ИИ или нет?"):
            with self.subTest(q=question):
                session.reset()
                reply = session.answer(question).casefold()
                self.assertNotRegex(reply, r"\bя (?!не )(?:\w+ )?(?:программа|бот|нейросеть|ии|робот)\b|от лица студента|вне игры я")

    def test_spectator_correcting_own_words_is_not_denied(self):
        from turing_bot.session import Session
        session = Session()
        session.answer("Я говорил, что я из Шымкента. А ты откуда?")
        reply = session.answer("Я же сказал Шымкент, ты слышал вообще?")
        self.assertNotRegex(reply.casefold(), r"путаешь|не говорил|что не так")
        self.assertLessEqual(len(reply), 300)

    def test_general_questions_are_not_hijacked(self):
        for question in ("почему летом жарко", "кто ректор Назарбаев Университета",
                         "какой номер у скорой помощи", "как докажешь теорему Пифагора"):
            with self.subTest(q=question):
                self.assertIsNone(self.profile.answer(question))


if __name__ == "__main__":
    unittest.main()
