"""
张仪端到端验证桥接实验 v0.1
核心问题：cos_sim能否桥接到任务性能衰减？
方法：对同一函数的多种等价变体，测量cos_sim与执行一致性之间的关系
"""
import json, math, sys, os
sys.path.insert(0, '/mnt/i/hermes/ita')

# 测试函数集：每个函数有3个语义等价的变体
TEST_FUNCTIONS = {
    "factorial": {
        "variants": [
            # 变体A：递归写法
            ("def factorial(n):\n    return 1 if n <= 1 else n * factorial(n-1)\n", 
             "def test_factorial():\n    assert factorial(5) == 120\n    assert factorial(0) == 1\n    assert factorial(1) == 1\n"),
            # 变体B：迭代写法  
            ("def factorial(n):\n    result = 1\n    for i in range(2, n+1):\n        result *= i\n    return result\n",
             "def test_factorial():\n    assert factorial(5) == 120\n    assert factorial(0) == 1\n    assert factorial(1) == 1\n"),
            # 变体C：while循环
            ("def factorial(n):\n    r = 1\n    while n > 1:\n        r *= n\n        n -= 1\n    return r\n",
             "def test_factorial():\n    assert factorial(5) == 120\n    assert factorial(0) == 1\n    assert factorial(1) == 1\n"),
        ]
    },
    "fibonacci": {
        "variants": [
            ("def fib(n):\n    return n if n <= 1 else fib(n-1) + fib(n-2)\n",
             "def test_fib():\n    assert fib(10) == 55\n    assert fib(0) == 0\n    assert fib(1) == 1\n"),
            ("def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
             "def test_fib():\n    assert fib(10) == 55\n    assert fib(0) == 0\n    assert fib(1) == 1\n"),
            ("def fib(n):\n    if n == 0: return 0\n    if n == 1: return 1\n    return fib(n-1) + fib(n-2)\n",
             "def test_fib():\n    assert fib(10) == 55\n    assert fib(0) == 0\n    assert fib(1) == 1\n"),
        ]
    },
    "sorting": {
        "variants": [
            ("def sort_list(arr):\n    return sorted(arr)\n",
             "def test_sort():\n    assert sort_list([3,1,2]) == [1,2,3]\n    assert sort_list([]) == []\n    assert sort_list([5]) == [5]\n"),
            ("def sort_list(arr):\n    result = list(arr)\n    result.sort()\n    return result\n",
             "def test_sort():\n    assert sort_list([3,1,2]) == [1,2,3]\n    assert sort_list([]) == []\n    assert sort_list([5]) == [5]\n"),
            ("def sort_list(arr):\n    a = arr[:]\n    n = len(a)\n    for i in range(n):\n        for j in range(n-1-i):\n            if a[j] > a[j+1]:\n                a[j], a[j+1] = a[j+1], a[j]\n    return a\n",
             "def test_sort():\n    assert sort_list([3,1,2]) == [1,2,3]\n    assert sort_list([]) == []\n    assert sort_list([5]) == [5]\n"),
        ]
    },
    "binary_search": {
        "variants": [
            ("def bs(arr, t):\n    l, r = 0, len(arr)-1\n    while l <= r:\n        m = (l+r)//2\n        if arr[m] == t: return m\n        elif arr[m] < t: l = m+1\n        else: r = m-1\n    return -1\n",
             "def test_bs():\n    assert bs([1,2,3,4,5], 3) == 2\n    assert bs([1,2,3,4,5], 6) == -1\n    assert bs([], 1) == -1\n"),
            ("def bs(arr, target):\n    left, right = 0, len(arr) -1\n    while left <= right:\n        mid = left + (right-left)//2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            left = mid+1\n        else:\n            right = mid-1\n    return -1\n",
             "def test_bs():\n    assert bs([1,2,3,4,5], 3) == 2\n    assert bs([1,2,3,4,5], 6) == -1\n    assert bs([], 1) == -1\n"),
            ("def bs(arr, t):\n    if not arr: return -1\n    def helper(lo, hi):\n        if lo > hi: return -1\n        m = (lo+hi)//2\n        if arr[m] == t: return m\n        if arr[m] > t: return helper(lo, m-1)\n        return helper(m+1, hi)\n    return helper(0, len(arr)-1)\n",
             "def test_bs():\n    assert bs([1,2,3,4,5], 3) == 2\n    assert bs([1,2,3,4,5], 6) == -1\n    assert bs([], 1) == -1\n"),
        ]
    }
}

def cos_similarity(a, b):
    """近似余弦相似度：基于字符n-gram重叠"""
    def ngrams(s, n=3):
        return set(s[i:i+n] for i in range(len(s)-n+1))
    ag = ngrams(a); bg = ngrams(b)
    if not ag or not bg: return 0.0
    return len(ag & bg) / math.sqrt(len(ag) * len(bg))

def jaccard_similarity(a, b):
    """Jaccard相似度：基于token重叠"""
    ta = set(a.split()); tb = set(b.split())
    if not ta or not tb: return 0.0
    return len(ta & tb) / len(ta | tb)

def execute_and_test(code, test_code):
    """执行代码并运行测试"""
    try:
        ns = {}
        exec(code, ns)
        exec(test_code, ns)
        return True, None
    except Exception as e:
        return False, str(e)

def run_zhangyi_experiment():
    """主实验：对每个函数族，比较变体间的cos_sim与执行一致性"""
    results = []
    
    for func_name, data in TEST_FUNCTIONS.items():
        variants = data["variants"]
        n = len(variants)
        
        for i in range(n):
            for j in range(i+1, n):
                code_a, test_a = variants[i]
                code_b, test_b = variants[j]
                
                # 计算相似度指标
                cos_sim = cos_similarity(code_a, code_b)
                jac_sim = jaccard_similarity(code_a, code_b)
                char_ratio = min(len(code_a), len(code_b)) / max(len(code_a), len(code_b))
                
                # 执行测试
                # 变体A的代码 + 变体B的测试
                ok_a_on_b, err_a = execute_and_test(code_a, test_b)
                ok_b_on_a, err_b = execute_and_test(code_b, test_a)
                
                # 两个变体都在自己的测试上通过
                ok_a_self, _ = execute_and_test(code_a, test_a)
                ok_b_self, _ = execute_and_test(code_b, test_b)
                
                cross_pass = (1 if ok_a_on_b else 0) + (1 if ok_b_on_a else 0)
                
                results.append({
                    "func": func_name,
                    "pair": f"V{i+1}-V{j+1}",
                    "cos_sim_ngram": round(cos_sim, 4),
                    "jaccard_sim": round(jac_sim, 4),
                    "char_ratio": round(char_ratio, 4),
                    "self_pass": ok_a_self and ok_b_self,
                    "cross_pass_rate": cross_pass / 2,
                    "cross_pass": cross_pass == 2,
                })
    
    return results

def analyze_results(results):
    """分析cos_sim与cross_pass之间的关系"""
    high_sim = [r for r in results if r["cos_sim_ngram"] >= 0.5]
    low_sim = [r for r in results if r["cos_sim_ngram"] < 0.5]
    
    high_ok = sum(1 for r in high_sim if r["cross_pass"])
    low_ok = sum(1 for r in low_sim if r["cross_pass"])
    
    all_ok = sum(1 for r in results if r["cross_pass"])
    
    # 模拟"量化后"的情景：如果字符相似度下降（模拟信息损失），执行一致性如何？
    # 实际编码器做不到，但我们可以模拟：压缩代码(移除注释/缩短变量名)→测试是否仍通过
    
    print("=" * 60)
    print("张仪端到端验证桥接实验")
    print("=" * 60)
    print(f"\n总计测试对：{len(results)}")
    print(f"完全交叉通过：{all_ok}/{len(results)} ({all_ok/len(results)*100:.1f}%)")
    
    if high_sim:
        print(f"\n高相似度(cos>=0.5, n={len(high_sim)})交叉通过率：{high_ok}/{len(high_sim)} ({high_ok/len(high_sim)*100:.1f}%)")
    if low_sim:
        print(f"低相似度(cos<0.5, n={len(low_sim)})交叉通过率：{low_ok}/{len(low_sim)} ({low_ok/len(low_sim)*100:.1f}%)")
    
    print(f"\n--- 逐对详情 ---")
    for r in results:
        status = "✅" if r["cross_pass"] else "❌"
        print(f"  {status} {r['func']:15s} {r['pair']:6s} cos={r['cos_sim_ngram']:.3f} jac={r['jaccard_sim']:.3f} cross={r['cross_pass_rate']:.0%}")
    
    print(f"\n--- 张仪判定 ---")
    if all_ok == len(results):
        print("✅ 所有语义等价变体交叉测试通过。")
        print("   结论：在当前数据集上，即使cos_sim低至0.2-0.3，执行一致性=100%。")
        print("   这意味着cos_sim是执行一致性的保守下界（低cos_sim不意味着执行失败）。")
    else:
        fail_count = len(results) - all_ok
        task_decay = fail_count / len(results)
        print(f"⚠️ {fail_count}/{len(results)} 对交叉测试失败，任务衰减={task_decay:.1%}")
        if task_decay > 0.1:
            print("   ❌ 任务衰减>10%！ITA轨道需要止损讨论！")
        elif task_decay > 0.05:
            print("   ⚠️ 任务衰减>5%，需要进一步分析。")
        else:
            print("   ✅ 任务衰减≤5%，cos_sim可作为廉价代理指标。")
    
    print(f"\n--- 核心发现 ---")
    cos_values = [r["cos_sim_ngram"] for r in results]
    cross_values = [r["cross_pass_rate"] for r in results]
    
    # 相关性分析
    n = len(cos_values)
    if n > 1:
        mean_cos = sum(cos_values)/n; mean_cross = sum(cross_values)/n
        cov = sum((cos_values[i]-mean_cos)*(cross_values[i]-mean_cross) for i in range(n))/n
        var_cos = sum((x-mean_cos)**2 for x in cos_values)/n
        var_cross = sum((x-mean_cross)**2 for x in cross_values)/n
        if var_cos > 0 and var_cross > 0:
            corr = cov / math.sqrt(var_cos * var_cross)
            print(f"cos_sim与执行一致性相关系数：{corr:.3f}")
            if abs(corr) < 0.3:
                print("⚠️ 相关性极弱！cos_sim不能作为D_sem的代理指标——这是ITA的致命发现。")
            elif corr > 0.5:
                print("✅ 中等正相关，cos_sim可作为D_sem的弱代理指标。")
    
    return results

if __name__ == "__main__":
    results = run_zhangyi_experiment()
    analyze_results(results)
    # 保存结果
    with open("/mnt/i/hermes/ita/experiments/zhangyi_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n结果已保存至 ita/experiments/zhangyi_results.json")
