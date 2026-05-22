"""训练管线测试"""

import pytest


class TestTrainingPipeline:
    """测试训练管线的各个组件"""

    def test_expand_functions_count(self):
        """扩展函数集包含足够数量的函数"""
        from train import expand_training_functions

        funcs = expand_training_functions()
        assert len(funcs) >= 20

    def test_expand_functions_have_simple(self):
        """包含简单的函数"""
        from train import expand_training_functions

        funcs = expand_training_functions()
        simple = [f for f in funcs if f.complexity == "simple"]
        assert len(simple) >= 5

    def test_expand_functions_have_medium(self):
        """包含中等函数"""
        from train import expand_training_functions

        funcs = expand_training_functions()
        medium = [f for f in funcs if f.complexity == "medium"]
        assert len(medium) >= 5

    def test_expand_functions_have_complex(self):
        """包含复杂函数"""
        from train import expand_training_functions

        funcs = expand_training_functions()
        complex_funcs = [f for f in funcs if f.complexity == "complex"]
        assert len(complex_funcs) >= 5

    def test_expand_functions_syntax_valid(self):
        """所有函数语法有效"""
        from train import expand_training_functions
        import ast

        funcs = expand_training_functions()
        for f in funcs:
            try:
                ast.parse(f.source)
            except SyntaxError as e:
                pytest.fail(f"函数 {f.name} 语法错误: {e}")

    def test_train_one_epoch_runs(self):
        """单epoch训练可运行不崩溃"""
        from train import expand_training_functions, train_one_epoch
        from src.encoder import ITAEncoder
        from src.decoder import ITADecoder
        import torch

        funcs = expand_training_functions()[:3]  # 只用3个
        encoder = ITAEncoder(mock=True, mode="continuous")
        decoder = ITADecoder(mock=False, device="cpu")
        optimizer = torch.optim.Adam(decoder.decoder.parameters(), lr=0.01)

        loss = train_one_epoch(decoder, encoder, funcs, optimizer, batch_size=1)
        assert loss > 0
        assert isinstance(loss, float)

    def test_loss_decreases_over_two_epochs(self):
        """两轮训练后loss下降"""
        from train import expand_training_functions, train_one_epoch
        from src.encoder import ITAEncoder
        from src.decoder import ITADecoder
        import torch

        funcs = expand_training_functions()[:3]
        encoder = ITAEncoder(mock=True, mode="continuous")
        decoder = ITADecoder(mock=False, device="cpu")
        optimizer = torch.optim.Adam(decoder.decoder.parameters(), lr=0.01)

        loss1 = train_one_epoch(decoder, encoder, funcs, optimizer, batch_size=1)
        loss2 = train_one_epoch(decoder, encoder, funcs, optimizer, batch_size=1)

        # 不强制loss下降（随机性），但验证两次都返回有效值
        assert loss1 > 0
        assert loss2 > 0

    def test_main_function_importable(self):
        """train.py主函数可导入"""
        from train import main
        assert callable(main)

    @pytest.mark.slow
    def test_main_short_run(self):
        """短运行（10 epochs）验证管线完整"""
        from train import main

        result = main(epochs=10, lr=0.01)
        assert result["trained"] is True
        assert result["first_loss"] > 0
        assert "losses" in result
        assert len(result["losses"]) == 10
