# 如何扩展你的模型

这本书希望把「在 TPU 上把大语言模型做大、跑快」这件事讲清楚。我们会解释 TPU 如何工作、LLM 在真实硬件上到底怎么跑，以及在训练与推理时该如何选择并行方案，尽量避开通信瓶颈。在线版本： https://jax-ml.github.io/scaling-book。

### 致谢

本书由 Google DeepMind 的 Jacob Austin、Sholto Douglas、Roy Frostig、Anselm Levskaya、Charlie Chen、Sharad Vikram、Federico Lebron、Peter Choy、Vinay Ramasesh 与 Albert Webson 撰写。书中的许多关键想法最早由 James Bradbury 和 Reiner Pope 推导与沉淀。

本网站使用 Distill 风格的 Jekyll 主题，由 https://github.com/alshedivat/al-folio 与 Distill 团队制作。感谢！

### 本地运行

要在本地构建本仓库，你需要安装 Ruby、ImageMagick 和 Jupyter。在 macOS 上可以用 Homebrew 安装：

```
brew install imagemagick ruby
pip install jupyter
```

安装完成后，请确认 PATH 中使用的是正确版本的 Ruby（至少 Ruby 3.4.5）。然后你应该可以运行：

```
git clone https://github.com/jax-ml/scaling-book.git
cd scaling-book
bundle install
bundle exec jekyll serve
```

`jekyll serve` 成功后，书会在 `http://127.0.0.1:4000/scaling-book` 提供访问。

GitHub Pages 的部署由 GitHub Action 负责：main 分支每次有新提交都会自动触发。

### 生成单一文档

要把所有章节合并为一个、并统一格式的 Markdown 文件：

```bash
python bin/convert_to_single_md.py
```

脚本会在仓库根目录生成 `scaling-book-combined.md`，并会：
- 去掉 Jekyll frontmatter
- 把 `{% include figure.liquid %}` 转成标准 Markdown 图片
- 把站内页面链接转成锚点链接
- 把行内 `$$` 数学公式转成 `$`
- 移除不支持的 LaTeX 命令（并给出警告）

要把合并后的 Markdown 转成 Word：

```bash
pandoc scaling-book-combined.md -o scaling-book.docx
```

### 贡献与联系

如果你发现问题或有疑问，欢迎直接在网站里留言（由 Giscus 提供评论功能），或在 GitHub discussion 里讨论。也欢迎提 PR。你也可以邮件联系：jaaustin [at] google [dot] com。

如果要在 GitHub 上贡献代码，你需要签署 Google 的「贡献者许可协议」（CLA）。签署地址： https://cla.developers.google.com/clas。

### 引用

学术场景引用请使用：

```Austin et al., "How to Scale Your Model", Google DeepMind, online, 2025.```

BibTeX：

```
@article{scaling-book,
  title = {How to Scale Your Model},
  author = {Austin, Jacob and Douglas, Sholto and Frostig, Roy and Levskaya, Anselm and Chen, Charlie and Vikram, Sharad and Lebron, Federico and Choy, Peter and Ramasesh, Vinay and Webson, Albert and Pope, Reiner},
  publisher = {Google DeepMind},
  howpublished = {Online},
  note = {Retrieved from https://jax-ml.github.io/scaling-book/},
  year = {2025}
}
```

![dragon](assets/img/dragon.png)

*本书最初的名字叫 “How To Scale Your Dragon”（致敬梦工厂电影），所以才会有这些“龙”的视觉元素。*
