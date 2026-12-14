import unittest
from unittest.mock import patch
from langchain_core.runnables import RunnableLambda
from langchain_core.messages import AIMessage, HumanMessage
import simple_chain as sc
import rag_lcel as dialog
import multi_chain as router

class Checks(unittest.TestCase):
    def test_classifier(self):
        self.assertEqual(sc.pick_category("доступ? Категория: Инцидент."),"инцидент")
        self.assertEqual(sc.pick_category("нет"),"не определено")
        self.assertEqual(sc.pick_category("доступ, регламент"),"доступ")
        chain = sc.build_full_chain(RunnableLambda(lambda x:"регламент"))
        out = chain.invoke({"question":"Как оформить отпуск?"})
        self.assertEqual(out["action"],"специалисту")
        self.assertEqual(out["sources"],[])

    def test_dialog(self):
        history = [HumanMessage(content="насос"),AIMessage(content="ответ")]*5
        self.assertEqual(len(dialog.trim_history(history,5)),4)
        self.assertEqual(len(history),10)
        self.assertEqual(dialog.trim_history(history,0),[])
        self.assertEqual(dialog.dialog_step("первый",[],None)["standalone"],"первый")
        model = RunnableLambda(lambda x:" Насос НМ-205? ")
        self.assertEqual(dialog.dialog_step("а он?",history,model)["standalone"],"Насос НМ-205?")

    def test_routes(self):
        chain = router.build_router_chain(RunnableLambda(lambda x: "ответ"))
        for case in router.CASES:
            out = chain.invoke({"question":case["question"]})
            self.assertEqual(out["route"].split()[0],case["route"])
        self.assertTrue(router.mentions_equipment("км 101"))
        self.assertEqual(router.classify("Загазованность"),"safety")

    def test_no_model(self):
        def forbidden(x):
            self.fail("Модель вызвана")
        chain = router.build_router_chain(RunnableLambda(forbidden))
        self.assertEqual(chain.invoke({"question":"Искрит датчик"})["route"],"safety -> человеку")
        self.assertEqual(chain.invoke({"question":"?"})["route"],"уточнить")


if __name__ == "__main__":
    unittest.main(verbosity=2)
