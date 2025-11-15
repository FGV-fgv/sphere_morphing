# nir_shared_lib
`nir_shared_lib`は座標変換やtf取得、変数型変換、フィルターなど使用頻度が高い関数を汎用的に使用可能な共有ライブラリです。  
関数の詳細については、[function_reference.md](./function_reference.md)に記載しています。  
不足していて必要そうな関数がありましたら、各自追加をお願いします。 
また追加した人は`README.md`と`function_reference.md`の更新もお願いします。  
2025年1月30日時点では、ros1にのみ対応しています。

- [nir\_shared\_lib](#nir_shared_lib)
  - [変更履歴](#変更履歴)
  - [導入方法](#導入方法)
  - [使用方法](#使用方法)
  - [実装済み関数一覧](#実装済み関数一覧)
    - [filter](#filter)
      - [移動平均フィルター (Average Filter)](#移動平均フィルター-average-filter)
      - [hampelフィルター (Hampel Filter)](#hampelフィルター-hampel-filter)
      - [カルマンフィルター (Kalman Filter)](#カルマンフィルター-kalman-filter)
      - [ローパスフィルター (Low Pass Filter)](#ローパスフィルター-low-pass-filter)
      - [移動中央値フィルター (Median Filter)](#移動中央値フィルター-median-filter)
      - [閾値フィルター (Threshold Filter)](#閾値フィルター-threshold-filter)
    - [tool](#tool)
      - [座標変換ツール (coordinate\_transformation\_tool)](#座標変換ツール-coordinate_transformation_tool)
      - [ROSトピック型・座標変換ツール (ros\_conversion\_tool)](#rosトピック型座標変換ツール-ros_conversion_tool)
      - [便利ツール (various\_tool)](#便利ツール-various_tool)
      - [PIDツール (pid\_tool)](#pidツール-pid_tool)
    - [グラフ可視化ツール (matplotlibcpp)](#グラフ可視化ツール-matplotlibcpp)

## 変更履歴
 - 2025-1-30 初版 畑野勝

## 導入方法
1. `catkin_ws`などのワークスペース内のsrcフォルダに下記コマンドで、`nir_shared_lib`をダウンロードしてください
    ```
    git clone http://git-server.local/nir_shared_pkg/nir_shared_lib.git
    ```

2. `catkin_make`などのコマンドでワークスペース全体をコンパイルしてください
   
3. nir_shared_libを導入したいパッケージの`package.xml`に以下の2行を追加してください
    ```
    <build_depend>nir_share_lib</build_depend>
    <run_depend>nir_share_lib</run_depend>
    ```

4. nir_shared_libを導入したいパッケージの`CMakeLists.txt`内の上の方にあると思われる`find_packeage`の部分に以下のように追記してください
    ```
    find_package(
      ...
      ...
      ...
      ...
      nir_shared_lib
    )
    ```
    ※`...`は、他のパッケージを示しています。

5. 再度、`catkin_make`などでワークスペース全体をコンパイルしてください

## 使用方法
1. `nir_shared_lib`内の使用したい関数が記載されたhppファイルを、プログラムの最初の部分でincludeしてください

    例
    ```
    #include "nir_shared_lib/tool/ros_conversion_tool.hpp"
    #include "nir_shared_lib/tool/various_tool.hpp"
    #include "nir_shared_lib/tool/pid_tool.hpp"
    #include "nir_shared_lib/filter/various_average_filter.hpp"
    ```

2. その後、プログラム内でインスタンスを作成すれば使用可能です。

    例
    ```
    VariousTool m_tool;
    ROSConversionTool m_rct;
    ```

## 実装済み関数一覧

### filter

#### [移動平均フィルター (Average Filter)](./function_reference.md/#移動平均フィルター-average-filter)
  詳細は[こちら](./function_reference.md/#移動平均フィルター-average-filter)

#### [hampelフィルター (Hampel Filter)](./function_reference.md/#hampelフィルター-hampel-filter)
  詳細は[こちら](./function_reference.md/#hampelフィルター-hampel-filter)

#### [カルマンフィルター (Kalman Filter)](./function_reference.md/#カルマンフィルター-kalman-filter)
  詳細は[こちら](./function_reference.md/#カルマンフィルター-kalman-filter)

#### [ローパスフィルター (Low Pass Filter)](./function_reference.md/#ローパスフィルター-low-pass-filter)
  詳細は[こちら](./function_reference.md/#ローパスフィルター-low-pass-filter)

#### [移動中央値フィルター (Median Filter)](./function_reference.md/#移動中央値フィルター-median-filter)
  詳細は[こちら](./function_reference.md/#移動中央値フィルター-median-filter)

#### [閾値フィルター (Threshold Filter)](./function_reference.md/#閾値フィルター-threshold-filter)
  詳細は[こちら](./function_reference.md/#閾値フィルター-threshold-filter)


### tool

#### [座標変換ツール (coordinate_transformation_tool)](./function_reference.md/#座標変換ツール-coordinate_transformation_tool)
  `Eigen3`によって実装された座標変換ツールです。
  使用するためには、`Eigen3`をインストールする必要があります。
  また、このツールはROSに依存していないため、非ROS環境でも動作します。

  ※ 2025-1-30時点では、`coordinate_transformation_tool`内のオイラー角・クォ-タニオン相互変換関数`Quat2Euler`、`Euler2Quat`にエラーが確認されています。

  詳細は[こちら](./function_reference.md/#座標変換ツール-coordinate_transformation_tool)

#### [ROSトピック型・座標変換ツール (ros_conversion_tool)](./function_reference.md/#rosメッセージ型座標変換ツール-ros_conversion_tool)
  ROSのメッセージ型変換(例 `geometry_msgs::Pose` <-> `tf::StampedTransform`)やROSのメッセージ(geometry_msgs::Pose, geometry_msgs::Point, geometry_msgs::Quaternionなど)を使用した座標変換が実装されています。  
  ROSのメッセージ型変換には、ROSメッセージからEigen3への変換も含まれます。

  座標変換については、ROSのメッセージ型をEigen3の変数に変換後、`coordinate_transformation_tool`を呼び出しています。

  詳細は[こちら](./function_reference.md/#rosメッセージ型座標変換ツール-ros_conversion_tool)

#### [便利ツール (various_tool)](./function_reference.md/#便利ツール-various_tool)
  ROSで使用頻度が高い、TF取得・発信やgeomtry_msgs::Twistやgeomtry_msgs::Accelの制限関数が実装されています。
  また、それ以外にも平均値・中央値計算や、CSV読み取り・出力についても実装されています。

  詳細は[こちら](./function_reference.md/#便利ツール-various_tool)

#### [PIDツール (pid_tool)](./function_reference.md/#pidツール-pid_tool)
  PID制御を簡潔化するためのツールが含まれています。

  詳細は[こちら](./function_reference.md/#pidツール-pid_tool)

### [グラフ可視化ツール (matplotlibcpp)](./function_reference.md/#グラフ可視化ツール-matplotlibcpp)
  pythonのmatplotlibをC++で使用するためのツールです。
  このツールを使用することで、C++内のデータをリアルタイムに可視化できます。
  ただし、使用するためにはPython3のインストールと、Python3の`Numpy`、`matplotlib`が必要です。

  詳細は[こちら](./function_reference.md/#グラフ可視化ツール-matplotlibcpp)