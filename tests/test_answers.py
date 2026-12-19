import unittest

from jab.modules.answers import ScreeningAnswerer

USER = {
    "Full name": "Test User",
    "Location": "Pune",
    "Expected salary": "10 LPA",
    "Salary": "5.95 LPA",
    "Mobile": "+91 9000000000",
    "Email": "u@example.com",
    "Notice period": "30 Days",
    "Date of birth": "01/01/2000",
    "Gender": "Male",
    "Preferred work location": "Pune, Mumbai",
}


class AnswerTest(unittest.TestCase):
    def setUp(self):
        self.a = ScreeningAnswerer(USER, 3)

    def test_rules(self):
        cases = {
            "What is your notice period?": "30 Days",
            "What is your expected CTC?": "10 LPA",
            "What is your current CTC?": "5.95 LPA",
            "How many years of experience do you have in Python?": "3",
            "Are you willing to relocate to Bangalore?": "Yes",
            "What is your current location?": "Pune",
            "What is your mobile number?": "+91 9000000000",
            "Do you have a valid passport?": "Yes",
            "Do you have experience in Full Stack Development?": "Yes",
            "Experience with React.js?": "3",
            "Are you currently residing in Gurugram or willing to relocate?": "Yes",
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(self.a.answer(question), expected)

    def test_numeric_text_answers(self):
        self.assertEqual(self.a.answer_text("Expected CTC (in lakhs)?"), "10")
        self.assertEqual(self.a.answer_text("Notice period in days?"), "30")
        self.assertEqual(self.a.answer_text("What is your mobile number?"), "+91 9000000000")

    def test_choose_option(self):
        choose = ScreeningAnswerer.choose_option
        self.assertEqual(choose("30 Days", ["15 Days or less", "1 Month", "30 Days"]), 2)
        self.assertEqual(choose("Yes", ["No", "Yes"]), 1)
        self.assertEqual(choose("3", ["0-1", "2", "3", "4+"]), 2)
        self.assertEqual(choose("Pune", ["Mumbai", "Pune, Maharashtra"]), 1)
        self.assertEqual(choose("zzz", ["Option A", "Option B"]), 0)
        self.assertEqual(choose("Yes", []), -1)


if __name__ == "__main__":
    unittest.main()
