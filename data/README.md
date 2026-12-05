# 示例语料

## sample_moon.txt

原创短篇《月光下的影子》，用于演示中文现代散文续写。随项目以 MIT 许可提供。

## xiyouji_excerpt.txt / xiyouji_full.txt

《西游记》前十回 / 一百回，明代吴承恩著，公有领域文本。转写来源：
<https://github.com/gazhikaba/xiyouji_txt>。

`xiyouji_full.txt` 用于 v2 更大模型的训练；`xiyouji_excerpt.txt` 用于轻量示例。

## poetry_subset.txt

从 [chinese-poetry](https://github.com/chinese-poetry/chinese-poetry) 仓库抽取的
《全唐诗》与《宋词》子集，该仓库以 MIT License 发布。原始诗词属于公有领域。

## 语料许可

代码本身使用 MIT 许可，语料不自动继承代码许可。若再分发，请分别遵守上述来源
的许可与署名要求。

## 生成合并语料

```bash
python3 scripts/build_corpus.py
# 可选：把用户明确同意采集的 QQ 消息并入
python3 scripts/build_corpus.py --include-collected
```

生成的 `v2_corpus.txt`、`data/collected/` 不进入 git。
