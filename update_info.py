import codecs
import re

# Update README.md
with codecs.open('README.md', 'r', 'utf-8') as f:
    text = f.read()

text = text.replace('https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline.git', 'https://github.com/rohanhake98/HireLens-Smarter-screening-faster-hiring.git')
text = text.replace('https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline/blob/main', 'https://github.com/rohanhake98/HireLens-Smarter-screening-faster-hiring/blob/main')
text = text.replace('https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline/issues', 'https://github.com/rohanhake98/HireLens-Smarter-screening-faster-hiring/issues')
text = text.replace('# Resume Screening RAG Pipeline', '# HireLens: Smarter screening, faster hiring')
text = text.replace('Hungreeee', 'rohanhake98')

with codecs.open('README.md', 'w', 'utf-8') as f:
    f.write(text)

# Update demo/interface.py
with codecs.open('demo/interface.py', 'r', 'utf-8') as f:
    text2 = f.read()

text2 = text2.replace('https://github.com/Hungreeee/Resume-Screening-RAG-Pipeline', 'https://github.com/rohanhake98/HireLens-Smarter-screening-faster-hiring')
text2 = text2.replace('Hungreeee', 'rohanhake98')

about_pattern = r'about_message = """[\s\S]*?"""'
new_about = '''about_message = """
  # About

  HireLens is an advanced RAG pipeline designed to streamline and improve the resume screening process for hiring managers.
  The aim of this project is to use state-of-the-art LLMs combined with Retrieval-Augmented Generation to find the best candidate effectively.

  The program is actively maintained and being improved. I really appreciate any contribution or feedback on [GitHub](https://github.com/rohanhake98/HireLens-Smarter-screening-faster-hiring).

  If you are interested, please don't hesitate to give me a star. ⭐
"""'''
text2 = re.sub(about_pattern, new_about, text2)

with codecs.open('demo/interface.py', 'w', 'utf-8') as f:
    f.write(text2)
