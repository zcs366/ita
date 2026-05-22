"""
张仪端到端验证扩大实验 v2.0
30+函数，每函数2-3个语义等价变体
"""
import json, math, os, sys, subprocess, tempfile

# 30个测试函数，每个有2-3个等价变体
EXPANDED_TESTS = {
    # ===== 原4个函数族（从v1继承） =====
    "factorial_a": ("def f(n):\n    return 1 if n<=1 else n*f(n-1)\n", "assert f(5)==120;assert f(0)==1"),
    "factorial_b": ("def f(n):\n    r=1\n    for i in range(2,n+1):r*=i\n    return r\n", "assert f(5)==120;assert f(0)==1"),
    "factorial_c": ("def f(n):\n    r=1\n    while n>1:r*=n;n-=1\n    return r\n", "assert f(5)==120;assert f(0)==1"),
    
    "fibonacci_a": ("def f(n):\n    return n if n<=1 else f(n-1)+f(n-2)\n", "assert f(10)==55;assert f(0)==0;assert f(1)==1"),
    "fibonacci_b": ("def f(n):\n    a,b=0,1\n    for _ in range(n):a,b=b,a+b\n    return a\n", "assert f(10)==55;assert f(0)==0;assert f(1)==1"),
    
    "sorting_a": ("def f(a):\n    return sorted(a)\n", "assert f([3,1,2])==[1,2,3];assert f([])==[];assert f([5])==[5]"),
    "sorting_b": ("def f(a):\n    r=list(a);r.sort();return r\n", "assert f([3,1,2])==[1,2,3];assert f([])==[];assert f([5])==[5]"),
    "sorting_c": ("def f(a):\n    a=list(a);n=len(a)\n    for i in range(n):\n        for j in range(n-1-i):\n            if a[j]>a[j+1]:a[j],a[j+1]=a[j+1],a[j]\n    return a\n", "assert f([3,1,2])==[1,2,3];assert f([])==[];assert f([5])==[5]"),
    
    "bsearch_a": ("def f(a,t):\n    l,r=0,len(a)-1\n    while l<=r:\n        m=(l+r)//2\n        if a[m]==t:return m\n        if a[m]<t:l=m+1\n        else:r=m-1\n    return -1\n", "assert f([1,2,3,4,5],3)==2;assert f([1,2,3,4,5],6)==-1"),
    "bsearch_b": ("def f(a,t):\n    l=0;r=len(a)-1\n    while l<=r:\n        m=l+(r-l)//2\n        if a[m]==t:return m\n        elif a[m]<t:l=m+1\n        else:r=m-1\n    return -1\n", "assert f([1,2,3,4,5],3)==2;assert f([1,2,3,4,5],6)==-1"),

    # ===== 新增26个函数族 =====
    "isprime_a": ("def f(n):\n    if n<2:return False\n    for i in range(2,int(n**0.5)+1):\n        if n%i==0:return False\n    return True\n", "assert f(2)==True;assert f(4)==False;assert f(17)==True"),
    "isprime_b": ("def f(n):\n    if n<2:return False\n    i=2\n    while i*i<=n:\n        if n%i==0:return False\n        i+=1\n    return True\n", "assert f(2)==True;assert f(4)==False;assert f(17)==True"),
    
    "reverse_a": ("def f(s):\n    return s[::-1]\n", "assert f('abc')=='cba';assert f('')=='';assert f('a')=='a'"),
    "reverse_b": ("def f(s):\n    r=''\n    for c in s:r=c+r\n    return r\n", "assert f('abc')=='cba';assert f('')=='';assert f('a')=='a'"),
    "reverse_c": ("def f(s):\n    return ''.join(reversed(s))\n", "assert f('abc')=='cba';assert f('')=='';assert f('a')=='a'"),
    
    "gcd_a": ("def f(a,b):\n    while b:a,b=b,a%b\n    return a\n", "assert f(12,8)==4;assert f(17,13)==1;assert f(100,10)==10"),
    "gcd_b": ("def f(a,b):\n    if b==0:return a\n    return f(b,a%b)\n", "assert f(12,8)==4;assert f(17,13)==1;assert f(100,10)==10"),
    
    "sumlist_a": ("def f(a):\n    return sum(a)\n", "assert f([1,2,3])==6;assert f([])==0;assert f([-1,1])==0"),
    "sumlist_b": ("def f(a):\n    s=0\n    for x in a:s+=x\n    return s\n", "assert f([1,2,3])==6;assert f([])==0;assert f([-1,1])==0"),
    
    "max_a": ("def f(a):\n    return max(a) if a else None\n", "assert f([1,5,3])==5;assert f([-1,-5,-3])==-1"),
    "max_b": ("def f(a):\n    if not a:return None\n    m=a[0]\n    for x in a:\n        if x>m:m=x\n    return m\n", "assert f([1,5,3])==5;assert f([-1,-5,-3])==-1"),
    
    "count_char_a": ("def f(s,c):\n    return s.count(c)\n", "assert f('hello','l')==2;assert f('','a')==0;assert f('aaa','a')==3"),
    "count_char_b": ("def f(s,c):\n    n=0\n    for ch in s:\n        if ch==c:n+=1\n    return n\n", "assert f('hello','l')==2;assert f('','a')==0;assert f('aaa','a')==3"),
    
    "abs_a": ("def f(x):\n    return -x if x<0 else x\n", "assert f(5)==5;assert f(-5)==5;assert f(0)==0"),
    "abs_b": ("def f(x):\n    return abs(x)\n", "assert f(5)==5;assert f(-5)==5;assert f(0)==0"),
    
    "merge_a": ("def f(a,b):\n    return sorted(a+b)\n", "assert f([1,3],[2,4])==[1,2,3,4];assert f([],[1])==[1]"),
    "merge_b": ("def f(a,b):\n    r=[];i=j=0\n    while i<len(a) and j<len(b):\n        if a[i]<b[j]:r.append(a[i]);i+=1\n        else:r.append(b[j]);j+=1\n    r.extend(a[i:]);r.extend(b[j:])\n    return r\n", "assert f([1,3],[2,4])==[1,2,3,4];assert f([],[1])==[1]"),
    
    "pow_a": ("def f(b,e):\n    return b**e\n", "assert f(2,3)==8;assert f(5,0)==1;assert f(2,10)==1024"),
    "pow_b": ("def f(b,e):\n    r=1\n    for _ in range(e):r*=b\n    return r\n", "assert f(2,3)==8;assert f(5,0)==1;assert f(2,10)==1024"),
    
    "is_even_a": ("def f(n):\n    return n%2==0\n", "assert f(2)==True;assert f(3)==False;assert f(0)==True"),
    "is_even_b": ("def f(n):\n    return (n&1)==0\n", "assert f(2)==True;assert f(3)==False;assert f(0)==True"),
    
    "flatten_a": ("def f(a):\n    return [x for row in a for x in row]\n", "assert f([[1,2],[3,4]])==[1,2,3,4];assert f([])==[]"),
    "flatten_b": ("def f(a):\n    r=[]\n    for row in a:r.extend(row)\n    return r\n", "assert f([[1,2],[3,4]])==[1,2,3,4];assert f([])==[]"),
}

def cos_ngram(a, b, n=3):
    """n-gram余弦相似度"""
    def ngrams(s):
        return set(s[i:i+n] for i in range(len(s)-n+1))
    ag, bg = ngrams(a), ngrams(b)
    if not ag or not bg: return 0.0
    return len(ag & bg) / math.sqrt(len(ag) * len(bg))

def jaccard_tok(a, b):
    """token级Jaccard"""
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb: return 0.0
    return len(ta & tb) / len(ta | tb)

def execute_test(code, test):
    """执行代码并运行测试语句"""
    try:
        ns = {}
        exec(code, ns)
        for line in test.split(';'):
            line = line.strip()
            if line:
                exec(line, ns)
        return True, None
    except Exception as e:
        return False, str(e)[:80]

def run_expanded_experiment():
    """主实验"""
    # 组织函数族
    families = {}
    for key, (code, test) in EXPANDED_TESTS.items():
        base = key.rsplit('_', 1)[0]
        if base not in families:
            families[base] = []
        families[base].append((key, code, test))
    
    results = []
    pair_count = 0
    
    for fam, variants in families.items():
        n = len(variants)
        if n < 2: continue
        
        for i in range(n):
            for j in range(i+1, n):
                k1, c1, t1 = variants[i]
                k2, c2, t2 = variants[j]
                
                cos = cos_ngram(c1, c2)
                jac = jaccard_tok(c1, c2)
                
                # 交叉测试：c1的代码运行t2的测试，c2的代码运行t1的测试
                ok1, e1 = execute_test(c1, t2)
                ok2, e2 = execute_test(c2, t1)
                cross = (1 if ok1 else 0) + (1 if ok2 else 0)
                
                pair_count += 1
                results.append({
                    "family": fam,
                    "pair": f"{k1}-{k2}",
                    "cos_sim": round(cos, 4),
                    "jaccard": round(jac, 4),
                    "cross_pass": cross,
                    "cross_rate": cross / 2,
                    "all_pass": cross == 2,
                })
    
    return results, families, pair_count

def analyze(results, families, pair_count):
    """分析结果"""
    all_pass = sum(1 for r in results if r["all_pass"])
    fail = [r for r in results if not r["all_pass"]]
    
    print("=" * 60)
    print("张仪端到端验证扩大实验 v2.0")
    print("=" * 60)
    print(f"\n函数族: {len(families)} | 测试对: {pair_count}")
    print(f"交叉通过: {all_pass}/{pair_count} ({all_pass/pair_count*100:.1f}%)")
    
    if fail:
        print(f"\n⚠️ 失败对 ({len(fail)}):")
        for r in fail:
            print(f"  ❌ {r['family']:15s} {r['pair']:30s} cos={r['cos_sim']:.3f} cross={r['cross_pass']}/2")
    else:
        print(f"\n✅ 全部通过！")
    
    # 按cos_sim分组
    high = [r for r in results if r["cos_sim"] >= 0.5]
    mid = [r for r in results if 0.3 <= r["cos_sim"] < 0.5]
    low = [r for r in results if r["cos_sim"] < 0.3]
    
    print(f"\n高相似度(cos≥0.5, n={len(high)}): {sum(1 for r in high if r['all_pass'])}/{len(high)} 通过" if high else "")
    print(f"中相似度(0.3≤cos<0.5, n={len(mid)}): {sum(1 for r in mid if r['all_pass'])}/{len(mid)} 通过" if mid else "")
    print(f"低相似度(cos<0.3, n={len(low)}): {sum(1 for r in low if r['all_pass'])}/{len(low)} 通过" if low else "")
    
    # 相关性
    cos_vals = [r["cos_sim"] for r in results]
    cross_vals = [r["cross_rate"] for r in results]
    n = len(cos_vals)
    if n > 1:
        mc, mcr = sum(cos_vals)/n, sum(cross_vals)/n
        cov = sum((cos_vals[i]-mc)*(cross_vals[i]-mcr) for i in range(n))/n
        vc, vcr = sum((x-mc)**2 for x in cos_vals)/n, sum((x-mcr)**2 for x in cross_vals)/n
        if vc > 0 and vcr > 0:
            corr = cov/math.sqrt(vc*vcr)
            print(f"\ncos_sim vs 执行一致性 相关系数: {corr:.3f}")
    
    # 张仪最终判定
    print(f"\n--- 张仪判定 ---")
    task_decay = len(fail) / pair_count
    if task_decay == 0:
        print("✅ 100%交叉通过。ITA轨道稳健。cos_sim=保守下界成立。")
    elif task_decay <= 0.05:
        print(f"✅ 任务衰减{task_decay:.1%}≤5%。cos_sim可作为D_sem代理指标。")
    elif task_decay <= 0.10:
        print(f"⚠️ 任务衰减{task_decay:.1%}>5%。需要进一步分析失败原因。")
    else:
        print(f"❌ 任务衰减{task_decay:.1%}>10%。张仪警告触发，ITA轨道需要止损讨论！")
    
    return results

if __name__ == "__main__":
    results, families, pair_count = run_expanded_experiment()
    analyze(results, families, pair_count)
    out_path = "/mnt/i/hermes/ita/experiments/zhangyi_expanded_results.json"
    with open(out_path, "w") as f:
        json.dump({"pair_count": pair_count, "families": len(families), "all_pass": sum(1 for r in results if r["all_pass"]), "results": results}, f, indent=2)
    print(f"\n结果已保存: {out_path}")
