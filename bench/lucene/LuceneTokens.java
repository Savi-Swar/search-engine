// Each stdin line through Anserini's default English analyzer (Lucene's
// StandardTokenizer, EnglishPossessiveFilter, LowerCaseFilter, the 33 stop
// words, Porter); one stdout line per input line, tokens joined by U+0001.
//
// javac -proc:none -cp anserini-fatjar.jar -d OUT LuceneTokens.java
// java -cp anserini-fatjar.jar:OUT LuceneTokens < lines.txt
import io.anserini.analysis.DefaultEnglishAnalyzer;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;

public class LuceneTokens {
  public static void main(String[] args) throws Exception {
    Analyzer analyzer = DefaultEnglishAnalyzer.newDefaultInstance();
    BufferedReader in =
        new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8), 1 << 16);
    BufferedWriter out =
        new BufferedWriter(new OutputStreamWriter(System.out, StandardCharsets.UTF_8), 1 << 16);
    String line;
    while ((line = in.readLine()) != null) {
      try (TokenStream ts = analyzer.tokenStream("contents", line)) {
        CharTermAttribute term = ts.addAttribute(CharTermAttribute.class);
        ts.reset();
        boolean first = true;
        while (ts.incrementToken()) {
          if (!first) out.write('\u0001');
          out.append(term);
          first = false;
        }
        ts.end();
      }
      out.write('\n');
    }
    out.flush();
  }
}
